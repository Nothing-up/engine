# Vast.ai GPU charter resilience audit

Dec 16, 2026 · @Justin

## Summary

The main risk to Vast resilience is the control plane, not the GPU market, and production bears it out. The coordinator moved from a long-lived Mac process to an Azure container, but the charter code still assumes its process outlives the voyage. In the 48 hours to 16 Dec, rollouts and recalls ended 23 of 108 hires, and 14 of those had to be cleaned up afterwards.

Twelve changes, ranked by return on effort against that production record, close the gap and the next-largest leaks. Six are small (under a day each). Production showed three problems that code reading alone missed:

- Hosts that can never pull the box image (GHCR blocked, or a pull retrying forever) are waited on for the full 15 minutes. 32 hires ended as `lost`, and 7 hedge pairs both ran out the timeout.
- Finished voyages are recorded as unfinished, and a store misconfiguration surfaces only after a GPU is hired and booted.
- The production charter terms differ from the code defaults: on demand only, unverified hosts allowed, 5 boxes at once, and stale overrides.

Two of the bugs were also reproduced locally: resume from a half-uploaded checkpoint (finding 2), and a single dropped API connection banning a healthy host (finding 3).

Expected gains by area:

- **Stability:** deploys no longer orphan boxes; doomed hosts are released in seconds; finished voyages are recorded as finished.
- **Cost:** no GPU idling while checkpoints are copied home (5.7 to 9.2 min per finished arm in production) or while a trainer hangs; fewer setups on hosts that never come up.
- **Speed:** shorter setup, and release straight after the final checkpoint is committed.
- **Future providers:** one lifecycle interface lets RunPod, Lambda or Azure GPU VMs plug in as adapters, and take over when Vast has no offers.

## Scope and method

The audit covers every step a chartered voyage takes on Vast.ai in `nothingup-engine`, as of commit `03152fb` (16 Dec 2026). Paths below are relative to `src/nothingup/`.

| Area | Modules read |
| --- | --- |
| Vast API client | `viable/s1_operations/vast.py` |
| Voyage orchestration | `charter.py`, `charter_poll.py`, `charter_quote.py`, `preemption.py`, `warm.py`, `sea_trial.py`, `cargo.py` (all in `viable/s1_operations/`) |
| Box transport | `viable/s1_operations/box.py`: SSH, rsync, tar, environment sync, launch, polling |
| Coordinator and lanes | `viable/s2_coordination/lanes.py`, `lane_daemon.py`, `charter.py` (berths), `notifier.py` |
| Audit and sweep | `viable/s3star_audit/charter.py`, `sweep.py` |
| Pricing and measurement | `viable/s4_intelligence/market.py`, `hires.py`, `viable/s5_policy/charter.py` |
| Checkpoints | `kernel/object_store.py`, `step_torch.py`, `train_torch.py`, `trainer.py`, `train_common.py` |
| Infrastructure | `infra/main.bicep`, `scripts/deploy_azure.sh`, `Dockerfile.cuda`, `.github/workflows/cuda-image.yml` |

Method: code reading; two reproductions run locally against fakes, with no real Vast or Azure calls; and a production review of the live spend log (`metasystem.s3_spend_events`) and charter terms (`metasystem.s5_charter_terms`), covering 108 hires in the 48 hours to 16 Dec 2026. I haven't re-run the production queries, so those figures are as that review reports them. The baseline below comes from measurements in the code's own comments, for longer-run context.

| Baseline measure | Value | Recorded in |
| --- | --- | --- |
| Hires that died before training | 31 of 86 (36%) | Vast failures audit of 14 Nov, cited in `charter.py` |
| RTX 5090 setup failure rate | 58% | `charter.py` comment |
| Median setup per hire | 6.4 min | Training ROI analysis of 19 Nov, `charter.py` |
| Median trip home per hire | 1.9 min | Same analysis |
| Hires where setup plus trip home exceeded training | 10 of 34 | Same analysis |
| Idle H100 cost | about $62 a day | `vast.py`, `release` docstring |
| Default weekly budget | $30 | `s5_policy/charter.py`, `DEFAULTS` |

Production runs on charter terms that differ from the code defaults in `viable/s5_policy/charter.py`. Several findings depend on them.

| Term | Code default | Production, 16 Dec | Effect on this audit |
| --- | --- | --- | --- |
| `offer_type` | `auto` (bids for runs of 2 h or more) | `ondemand`, set 15 Dec | No preemptions in 48 h; findings 2 and 8 matter fully again when bids return |
| `max_instances` | 1 | 5, set 1 Dec | `ship_out` holds the lane only once 5 hires are out (finding 1) |
| `weekly_budget` | $30 | $250, set 27 Nov | The budget gate rarely binds |
| `keep_box_min` | 15 min | 45 min, set 1 Dec | A warm box can idle three times as long |
| `verified` | true | false, set 22 Nov | Unverified hosts are hired, including ones that can't reach GHCR (finding 11) |
| `min_inet_down_mbps` | 200 | 100 | A 12 GB image pull can take over 15 min on the slowest allowed line (finding 11) |
| `box_env` | `NOTHINGUP_TORCH_COMPILE_MODE` | Legacy `THORP_*` keys | Every key is dropped at hire, so those settings never reach the box (finding 12) |
| `image` | `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, set 15 Dec | The fallback when GHCR is unreachable is a CUDA 12.4 image under the 12.8 floor (finding 12) |
| `auto_release_orphans` | false | false | Correct until finding 1 lands |

Out of scope but reported in the same review: a signed-in operator on the Factory experiments page is still asked to sign in as an operator, so lane and queue controls don't work there.

Effort sizes used throughout: S is under a day, M is 1 to 3 days, L is 1 to 2 weeks, for one engineer who knows the code. They are estimates, not measurements.

## How a voyage runs today

Each hire is owned by one `charter sail` subprocess that the coordinator spawns in its own session, and that process alone watches and releases the box. State lives in four places: the coordinator container's local disk (lost on restart), Postgres (queue, at-sea rows, spend log, alerts), the box's own disk, and the `az://thorp-shards` bucket.

1. **Quote** (S4): the market is read per GPU class and priced on measured tokens a second plus median setup time, cheapest all-in quote first. Machines that failed before training in the last 7 days are excluded.
2. **Rehearse and gate** (S3 for S5): memory fit, cargo contents, evaluation share of the quote, weekly budget and account credit. A refusal costs nothing.
3. **Hire**: `PUT /asks/{offer}` with the label `thorp:<run id>`, logged to the spend log at once. On a class whose setups fail 40% of the time or more, a second box is hired and the first one up is kept.
4. **Provision**: wait up to 15 min for `running` and an SSH address, then up to 5 min for SSH to answer.
5. **Fit-out**, bounded by a 30-min deadline: bootstrap, GPU check, line-speed check, code upload, environment sync, multi-GPU, Node and kernel checks, VRAM-sizing pass trial, data cargo, ledger papers, shard pull, store credentials, launch.
6. **At sea**: polled over SSH every 60 s for an exit file and a live trainer. The sea trial judges speed from the first readings and resets the deadline. Checkpoints are rsynced home every 20 min, and the box uploads each one to the bucket in the background.
7. **Home**: final pull of checkpoints, logs and a ledger snapshot (3 tries), folded into Postgres. Then the box is released (DELETE retried for about 2 min) or kept warm for the next voyage (15 min by default, 45 in production).

What already protects a hire: release in a `finally`; SIGTERM and SIGHUP raise `Recalled`, which releases; the spend log is written at hire; an unanswered hire releases anything carrying its label; `charter attach` takes up a ship whose charter died; and the S3\* audit lists orphans and ghosts. The findings below are the gaps between these protections.

## Ranked by return on effort

Rank weighs how often a failure happened in production, what it cost, and the effort to fix it. Finding numbers are labels used throughout the doc; rank is the order to do them in.

| Rank | Finding | Improvement | Main gain | Effort | Production evidence, 48 h to 16 Dec |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | Survive coordinator restarts | Stability, cost | M | 23 hires ended by rollouts or recalls; 14 cleaned up afterwards |
| 2 | 2 | Checkpoints that can't resume half-uploaded | Resilience | S | Prerequisite for finding 5 and for any return to bids |
| 3 | 5 | Bucket as the only checkpoint path | Speed, cost | M | 3 finished arms idled 5.7 to 9.2 min each copying checkpoints home |
| 4 | 11 | Fail fast on hosts that can't pull the image | Cost, speed | S | 32 hires lost; 7 hedge pairs both ran the full 15-min timeout |
| 5 | 12 | Store, run-state and terms integrity | Stability | S | Finished runs recorded unfinished; a store permission fault found only after boot |
| 6 | 3 | Retry brief Vast API errors; stop blaming hosts | Stability | S | Reproduced locally; not separated out in the production log |
| 7 | 4 | At-sea watchdog | Cost, stability | S to M | Needed before multi-day runs |
| 8 | 9 | Alerts that reach a person | Stability | S | Needed before unattended nights and weekends |
| 9 | 7 | Faster fit-out | Speed | M | Average setup ran 209 to 901 s, depending on how the hire ended |
| 10 | 6 | Prefer proven hosts; price in risk | Cost | M | Unverified hosts allowed in production |
| 11 | 8 | Time-based checkpoints on interruptible boxes | Cost | S | No preemptions: production hires on demand only |
| 12 | 10 | One lifecycle interface for every provider | Future providers | L | Worth doing once phases 1 and 2 hold |

## 1. Survive coordinator restarts

A coordinator restart while a voyage is at sea orphans the box, leaves it billing with nothing watching, and blocks the Vast lane until someone runs `thorp charter attach` by hand. Effort M; the highest-value change in this audit.

**What happens**

1. `scripts/deploy_azure.sh` (line 90) moves `thorp-coordinator` to the new image on every deploy. Platform restarts, out-of-memory kills and scale events do the same.
2. The coordinator's SIGTERM handler (`cli.py`, `_cmd_coordinator`) exits without signalling its charters. Charters run in their own sessions by design (`lane_daemon.py:136`, `start_new_session=True`), so on the Mac a coordinator restart never reached a voyage.
3. In a container that design backfires. After the 60 s grace (`infra/main.bicep:479`) every process in the container is killed, and the charter's `finally: _release` never runs.
4. The new coordinator's `_adopt` (`lanes.py:1032`) finds no live process, records the voyage as `lost`, and alerts with a hint to run `thorp charter attach`.
5. The box keeps training and uploading checkpoints, which is good. Once the trainer exits, it sits idle and billing.
6. `ship_out` (`lanes.py:469`) holds every Vast line once the hires out reach `max_instances`: 1 by default, 5 in production. Production reports a single orphan blocking the lane, which `ship_out` alone doesn't explain (see the open questions).
7. The at-sea row is gone, so with an empty queue the autoscaler (`main.bicep:556` counts queue and at-sea rows only) scales the coordinator to zero. Nothing then watches Vast: the S3\* sweep has no schedule in Azure.

**Two latent traps**

- Berths and `held_berths()` use `fcntl` lock files in the container's temp folder (`s2_coordination/charter.py:30` to `59`). No other process or container can see them, so from outside the charter every hire looks orphaned.
- `audit(release_orphans=True)` (`s3star_audit/charter.py:72`) releases every orphan with no deadline check, though S5 documents the term as "past their deadline". Turning on `auto_release_orphans` today would destroy healthy mid-voyage boxes.

**Impact**

In production, rollouts and recalls ended 23 of 108 hires in 48 hours, and 14 hires had to be reconciled by hand afterwards. One unnoticed H100 over a weekend costs about $125 (48 h at about $2.60 an hour), half the production weekly budget of $250. Each deploy during a voyage can also stall the Vast lane until a person acts.

**Fix**

1. Re-attach on startup. For each hire in the spend log with no live charter, read the instance at Vast. Running and inside its deadline: start `charter attach` as a seated, adopted line (the code exists in `charter_poll.attach`). Past its deadline or exited: bring it home and release it.
2. Replace local berths with a lease table, for example `metasystem.s2_berth_leases`: one row per berth holding the run, the instance and an `expires_at` about 5 min ahead, renewed on every poll, under a unique index per berth. `held_berths()`, the dashboard and the money alarm (finding 9) all read it. Avoid session advisory locks: they vanish silently when a connection drops, the database restarts, or a transaction pooler is added.
3. Make orphan release deadline-aware: release only hires past deadline plus grace that hold no live lease.
4. Count hires still out in the KEDA query (hired minus released in `metasystem.s3_spend_events`), so the coordinator stays up while any box bills.
5. Run the S3\* sweep as a Container Apps Job every 5 min, independent of the coordinator.
6. As a backstop, have `deploy_azure.sh` list at-sea voyages before rolling the coordinator. With re-attach in place a restart is harmless, so this only warns.
7. Keep the coordinator stateless. Durable state belongs in Postgres and the bucket, never on an SMB mount: Azure Files broke `fcntl` locks and SQLite, which is why commit `03152fb` moved `/app/data` back to local disk.

**Done when**

- [ ] Killing the coordinator mid-voyage in a fake-market test leads to re-attach within one poll of restart, with no `lost` record.
- [ ] A hire past its deadline at restart is released and costed.
- [ ] `held_berths()` sees a lease held by another process.
- [ ] `audit(release_orphans=True)` leaves a leased, in-deadline instance alone.
- [ ] The autoscaler keeps one replica while any hire is out.

## 2. Checkpoints that can't resume half-uploaded

Resume can pick a checkpoint whose upload never finished; the trainer then restarts from step 0, and its next step-100 save overwrites the good one in the bucket. Reproduced. Effort S.

**What happens**

- After each save, the trainer queues the checkpoint on `AsyncCheckpointUploader` (`kernel/object_store.py:468`), which calls `sync_up` (`object_store.py:76`). Files upload in parallel on 8 threads, so the small `state.json` lands well before the multi-GB `model.safetensors` and `optimizer.safetensors`.
- On a new box, `_maybe_pull_cloud_checkpoint` (`kernel/step_torch.py:467`) picks the highest `step-N` with a `state.json` in the bucket. It doesn't check the other files.
- `latest_checkpoint` (`kernel/train_common.py:800`) then rejects the pulled copy because `optimizer.safetensors` is missing. The trainer starts from step 0, or from its seed; nothing falls back to the previous complete step.
- A failed upload is logged and dropped, with no retry. At the end of training `flush()` waits at most 300 s, which a large checkpoint can exceed.

**When it bites**

Production hires on demand only (no preemptions in 48 h), so today it bites when a host goes offline or an instance is deleted mid-upload. It becomes the common case as soon as bids return: `offer_type: auto` picks them for every voyage of 2 h or more. Finding 5 depends on it too: once the bucket holds the only copy, an incomplete step must never pass for a complete one.

**Reproduction**

A local `file://` bucket held a complete `step-100`, and a `step-200` with only `state.json` and `model.safetensors`. Resume pulled `step-200`, `latest_checkpoint` returned nothing, and training would have started from step 0.

**Fix**

1. Commit with a manifest written last: upload every file, then write `step-N/_COMPLETE` holding the step and each file's size and sha256. Don't rely on upload order (such as `state.json` last): it breaks as soon as a file such as `ema.safetensors` is added.
2. Resume only from a step whose `_COMPLETE` exists and whose files match its sizes. Fall back one step at a time, and log what was skipped.
3. Retry failed uploads with backoff. Keep the local copy until its upload is confirmed, so retention never prunes a queued checkpoint.
4. Before writing the `.exit` file, flush the uploader with a timeout sized to the checkpoint (its bytes over the measured upload rate, times 2).
5. Check the sha256 on download where the time allows.

**Done when**

- [ ] The reproduction above resumes from `step-100`.
- [ ] A test that kills the uploader mid-upload resumes from the last complete step.
- [ ] A failed upload is retried, and its local copy survives retention until confirmed.

## 3. Retry brief Vast API errors; stop blaming hosts

One dropped connection or server error from Vast's API during start-up aborts the hire and blames the host: a 7-day ban, a lost rehire, and a step towards pausing the Vast lane. Reproduced. Effort S.

**What happens**

- `http_transport` (`viable/s1_operations/vast.py:65`) retries only HTTP 429. A connection error raises `VastUnreachable` at once, and any 5xx raises `VastError`.
- `wait_running` (`vast.py:291`) polls `show` every 10 s for up to 15 min, and `first_running` (`charter_quote.py:382`) does the same for hedged hires. Neither tolerates a transient error, so one failed poll out of about 90 ends the wait.
- `_sail_one` (`charter.py:860`) turns any `VastError` there into `NeverBoarded`, with the host's offer and machine marked to avoid.
- The release records the failure in `provision`, so `avoided_now` (`charter_quote.py:312`) bans the machine for 168 h. The rehire budget (1 on most classes) drops by one.
- `_charter_ended` (`lanes.py:1379`) counts it as a failed fit-out. Two in a row pause the lane until someone reopens it (`box_failures_before_pause: 2`).
- At sea, `detect_preemption` (`preemption.py:44`) reads any error from `show` as "not preempted" (finding 4).

**Why it happens more than it looks**

Several charters poll the same API at once; the code notes four charters reading the market in the same minute. Back-off on 429 is only 2 to 8 s.

**Fix**

1. In `http_transport`, retry idempotent calls (GET, DELETE and the search POST) on connection errors, timeouts and 5xx. Use jittered exponential back-off (1, 2, 4, 8, 16 s, about 60 s in total) and honour `Retry-After` on 429.
2. Leave the hire PUT as it is: an unanswered PUT may still have created an instance, and the label-based stray release already handles that.
3. In `wait_running` and `first_running`, tolerate transient errors until the timeout. Give up only on a definite state (`exited`, `offline`, gone) or the timeout itself.
4. Record "Vast's API didn't answer" apart from "the host never came up": no avoid entry, no breaker count, one retry of the same offer.
5. Share one rate-limited client per coordinator process, so concurrent charters don't trip 429s on each other.

**Done when**

- [ ] The reproduction (one dropped connection during `wait_running`) reaches `running`.
- [ ] A burst of 503s on `show` adds no avoid entry and no breaker count.
- [ ] A timed-out hire PUT still triggers the stray-release path.

## 4. At-sea watchdog for hung trainers and vanished boxes

A hung trainer or a vanished box keeps the voyage open until its deadline, which is the remaining hours times 1.5. A trainer that hangs an hour into a 10-hour H100 voyage bills about 13 more hours, roughly $35, before it is brought home. Effort S to M.

**What happens**

- `_watch` (`charter_poll.py:472`) ends a voyage only on an exit file, a dead trainer process, the deadline, or the sea trial's early verdict. It parses the latest step every 30 s, but only for the dashboard.
- A trainer stuck in a collective, a stalled data loader or a wedged object-store read stays alive and makes no steps. `Trial.feed` (`sea_trial.py:440`) logs "the box has slowed" at most hourly and takes no action.
- Vast is consulted only after 2 missed SSH polls (`charter_poll.py:510`). A box that still answers SSH after its GPU has dropped out (Xid errors) is never checked.
- `detect_preemption` (`preemption.py:44`) reads any exception from `show` as "not preempted", so a deleted instance (404) is waited on until the deadline.
- The preemption check is given the terms' `offer_type`, which is `auto`, not the hire's actual `bid` (`charter.py:1020`). The `intended_status` check for bids never runs when `auto` resolves to a bid.
- `Preempted` sets `penalize_host = False` for every cause, so an on-demand host that goes offline mid-voyage is never avoided.

**Fix**

1. Progress watchdog: track the last step and when it changed. With no new step for max(10 min, 5 × median step time + the longest evaluation or save seen), dump stacks (`py-spy dump`, `nvidia-smi`) into the run log, then relaunch from the last checkpoint (within `MAX_BOX_RESTARTS`) or end as `failed (stalled)`.
2. Check GPU health in the same poll: `nvidia-smi --query-gpu=utilization.gpu,memory.used`, and Xid lines in the kernel log where readable. Near-zero utilization for 10 min while "alive" counts as a stall.
3. Ask Vast about the instance every 5 min whatever SSH says. Treat 404 as gone; retry other errors (finding 3).
4. Pass the hire's resolved offer type, from its quote, to `detect_preemption`.
5. Penalise the host when an on-demand box goes offline or reports Xid or ECC errors. Keep `penalize_host = False` only for a genuine bid outbid.

**Done when**

- [ ] A fake box whose step counter freezes is relaunched once, then failed, inside the stall window.
- [ ] A 404 from `show` ends the voyage as `gone` within 5 min.
- [ ] A bid chosen by `auto` gets the bid checks.

## 5. Make the bucket the only checkpoint path

Checkpoints are copied home to a disk that is thrown away, while the GPU idles and Vast charges for the data sent out. The box already uploads every checkpoint to `az://thorp-shards`, so the copy home can go. Effort M; depends on finding 2.

**What happens**

- Since commit `03152fb`, the coordinator's `/app/data` is local container disk, lost on every restart.
- Mid-run, `bring_home(mid_run=True)` rsyncs the latest weights, any plateau checkpoint in full, the logs and a SQLite ledger snapshot every 20 min (`PULL_EVERY_MIN`).
- At the end, `_last_pull` (`charter_poll.py:584`) pulls every checkpoint, with up to 4 tries of 30 min per pull (`CHECKPOINT_PULLS`, `CHECKPOINT_PULL_S`) and 3 tries overall. The trainer has exited, so the GPU is idle and billing throughout.
- Checkpoints leave the box twice, once to Azure and once home. Vast charges per GB out (`inet_up_cost`), while the quote assumes 1 GB out per voyage (`market.py`, `UP_GB`).
- At home, `plan()` (`charter_quote.py:76`) uses the local `latest_checkpoint`, which needs the optimizer file that mid-run pulls leave out. After a restart or a preemption re-plan it prices the voyage from step 0: too many hours, a deadline that's too long, and a budget gate that may refuse.

In production, three finished arms idled 5.7 to 9.2 min each in `pulling_home` (341 s average trip home), with every checkpoint already in the bucket. The code's notes give the scale for larger runs: a 21m voyage's 1.6 GB came home at about 1.3 MB/s, around 20 min, and a 50m's checkpoints are about 6 GB.

**Fix**

1. End-of-voyage contract: the trainer flushes its final checkpoint to the bucket, with its completion marker (finding 2), before writing `.exit`. The charter checks the marker, pulls only the ledger snapshot, logs and gate log, then releases.
2. Drop mid-run checkpoint pulls. Keep a small mid-run pull of the ledger snapshot and logs for the dashboard, or have the box append its metrics to a file under its own SAS-scoped prefix in the bucket, for the coordinator to fold. Never give a Vast box Postgres credentials: its host has root on the machine.
3. Make home's `plan()` and `latest_checkpoint` read the newest complete step from the bucket.
4. Anything at home that reads weights (evaluations, export, seeding the next voyage) streams them from the bucket.
5. Add a bucket lifecycle rule for old non-plateau checkpoints; nothing prunes cloud checkpoints today.

**Done when**

- [ ] Release happens within about 1 min of `.exit` when the final checkpoint is committed.
- [ ] A re-plan after preemption starts from the bucket's newest complete step.
- [ ] No checkpoint bytes are rsynced home during a voyage.

## 6. Prefer proven hosts; price in risk

The cheapest offer is hired first, with no allowance for how often its class or machine fails. With 36% of hires dying before training, risk-adjusted selection is the largest cost lever after the bugs. Effort M.

**What happens**

- Host memory is negative only: a machine that failed before training is banned for 7 days (`avoided_now`, `charter_quote.py:312`). A machine that booted fast and trained at full speed gets no preference next time.
- `market.price` (`s4_intelligence/market.py:177`) prices a quote as (tokens ÷ measured rate + median setup) × $/h, plus storage and transfer. It ignores the class's setup failure rate and, for bids, its preemption rate.
- With `offer_type: auto`, `_priced` (`charter_quote.py:264`) takes the bid quote whenever its sticker cost is lower, with no allowance for preemptions.
- `hires.failures()` (`s4_intelligence/hires.py:188`) counts all history. A class that failed often before a fix stays above the 40% `HEDGE_RATE` for good, so every voyage on it hires two boxes and pays two setups.
- Offers are sorted by `dph_total` and cut at 25, so the cheapest hosts, often the least reliable, dominate.

**Fix**

1. Keep a per-machine record from the spend log: hires, setup time, first-try SSH, trial speed against best, preemptions, failures. Prefer machines with a good record when they are within 10 to 15% of the cheapest all-in quote.
2. Rank quotes by expected cost rather than sticker cost:

```latex
\mathbb{E}[\text{cost}] = (h_{\text{setup}} + h_{\text{train}})\,p \;+\; \frac{\hat f}{1-\hat f}\,c_{\text{failed}} \;+\; \lambda\, h_{\text{train}} \left(h_{\text{setup}} + \tfrac{1}{2}\Delta_{\text{ckpt}}\right) p
\qquad
\hat f = \min\!\left(\frac{\text{failures} + \alpha_0}{\text{hires} + \alpha_0 + \beta_0},\; 0.85\right)
```

Here p is the price an hour, c\_failed the median cost of a failed setup, λ preemptions an hour (zero on demand) and Δ\_ckpt the checkpoint interval in hours (finding 8). The failure rate f̂ is pulled towards a prior (α₀ = 1, β₀ = 3, a 25% rate) and capped at 0.85. A raw rate would send the cost to infinity for a host with 2 failures in 2 hires.

3. Use windowed rates (the last 30 days or last 20 hires, whichever covers more) for `class_failure_rate` and the hedge decision.
4. Let `auto` choose a bid only when its expected cost beats on-demand's.
5. Log the expected cost beside the sticker in each quote, so every choice can be explained.

**Done when**

- [ ] Each quote carries an expected cost, and the chosen quote is the cheapest by it.
- [ ] A machine with two good hires is chosen over an unknown one that is 5% cheaper.
- [ ] Hedging stops for a class once its recent failure rate falls below 40%.

## 7. Faster fit-out

Setup takes a median 6.4 min per hire and outweighs training on short voyages. Four changes shorten it without touching the trainer. Effort M.

**Image size**

- The prebuilt box image is about 12 GB (`charter.py`, the `PROVISION_PREBUILT_S` comment), and pulling it is most of the `provision` step.
- `Dockerfile.cuda` starts `FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04`. torch's pip wheels already bundle their own CUDA runtime, cuDNN and cuBLAS (the `nvidia-*` packages), so the base image's copies are dead weight.
- A plain Ubuntu or `nvidia/cuda:12.8.0-base` base should save several GB. Measure the image size and pull time per class before and after.

**Image tags**

- `box_image` (`charter.py:335`) probes `cuda-<hash>`, then `lock-<hash>`, `cu128` and `latest`, each with a 15 s timeout. `cuda-image.yml` publishes only `lock-<hash>`, `cu128` and `latest`, so the first probe always misses.
- Publish the `cuda-<hash>` tag too (it is designed to survive web and corpus dependency edits), or drop the probe.
- When the lock changes before its image is built, hires fall back to a stale image plus a `uv sync` capped at 180 s with a 5 MB/s floor (`box.py`, `ENV_MAX_S`), and many fail as slow lines. Build the image as part of the deploy, or hold charters until it exists.

**SSH connections**

- Every command and every 60 s poll opens a new SSH connection through Vast's proxy (`box.py:228` to `230`, no `ControlMaster`). Each pays a handshake and risks a proxy hiccup being counted as a missed poll.
- Share one connection per box with `ControlMaster=auto`, a short `ControlPersist=3m` and a per-box `ControlPath`, plus `ServerAliveInterval=15` and `ServerAliveCountMax=3`.
- Guard against a dead shared socket: a proxy that drops an idle connection without closing it leaves every command on that socket hanging. On SSH exit 255, close the master (`ssh -O exit`), remove the socket and retry once on a fresh connection.

**Step order**

- Fit-out is strictly serial: code upload, environment sync, multi-GPU check, Node install (up to 600 s), kernel check (up to 900 s), pass trial (up to 1,200 s), then the data cargo.
- Start the data cargo upload in the background once the code is aboard, and cancel it if a check fails. Upload is network-bound and the checks are GPU-bound, so they overlap well.
- Bake Node into the image for voyages that read `browser_tools`, instead of installing it on every hire.

**Done when**

- [ ] Median setup over the next 20 hires is compared with the 6.4-min baseline (`hires.setup()` already records it).
- [ ] Image size and pull time per class are recorded before and after the slimmer base.

## 8. Time-based checkpoints on interruptible boxes

Checkpoints are due by step count only (`kernel/train_common.py:571`, `checkpoint.every_steps`), so the work lost to a preemption depends on how fast the card is. A wall-clock interval on interruptible boxes caps that loss. Effort S.

Production hires on demand only (`offer_type: ondemand` since 15 Dec, no preemptions in 48 h), so this matters once bids return.

- A preemption loses about half a checkpoint interval of training, plus a new setup and the resume pull. The same `every_steps` can mean 3 min on an H100 and 40 min on a slower card or shape.
- Add `checkpoint.every_minutes`: a checkpoint is due when either the step or the time condition is met.
- Default it to 10 to 15 min on bid hires (passed through `box_env`, for example `NOTHINGUP_CHECKPOINT_EVERY_MIN`), and leave on-demand hires on steps.
- Uploads are already asynchronous, so the cost is the save itself. Measure save time per shape and keep it under about 5% of the interval.
- This depends on finding 2 (only complete checkpoints count) and feeds finding 6 (the interval enters a bid's expected cost).

**Done when**

- [ ] A bid voyage checkpoints at least every 15 min, whatever the card.
- [ ] Measured save time stays under 5% of training time.

## 9. Alerts that reach a person

In Azure, the alerts that need a person (release failed, orphan billing, lane paused, coordinator down) land only in a Postgres table. Effort S.

- `notifier.alert` (`s2_coordination/notifier.py:16`) writes to `metasystem.s5_alerts`, appends to `data/runs/alerts.log` on the container's disposable disk, and shows a macOS notification through `osascript`, which the container doesn't have.
- The coordinator-down check lives in the S3\* sweep, which has no schedule in Azure (finding 1), so a dead coordinator raises no alert at all.

**Fix**

1. Send `error` and `critical` alerts to an outside channel: email through Resend (already configured for `thorp-dash`) or a webhook such as Slack or Better Stack. Deduplicate per instance and per lane.
2. Add a heartbeat: the coordinator pings an uptime monitor on each poll, and 10 min of silence pages someone.
3. Add a money alarm: the S3\* sweep compares Vast's instance list with the leases from finding 1 and alerts on any instance billing for over 15 min with no live lease.
4. Put the next action in each alert: the `attach` or release command, or a dashboard link.

**Done when**

- [ ] Stopping the coordinator produces an outside page within 10 min.
- [ ] A failed release produces an email naming the instance and the command to run.

## 10. One lifecycle interface for every GPU provider

The charter is written against Vast directly, so adding RunPod, Lambda, Azure GPU VMs or the AU data-centre pool means touching the voyage, attach, audit, warm-pool and spend-log code. A provider-neutral lifecycle turns each new provider into an adapter, and lets a second provider take over when Vast has no offers. Effort L.

| Area | Today | Where |
| --- | --- | --- |
| Provider interface | `ComputeProvider` has only `search` and `launch_command`; `sail` never uses it | `compute_providers.py:41` |
| Lifecycle calls | `sail`, `attach`, the audit and the warm pool call `Vast` methods directly | `charter.py`, `charter_poll.py`, `s3star_audit/charter.py`, `warm.py` |
| Instance ids | The spend log's `instance` is a `BigInteger`; RunPod-style ids are strings | `records.py:147` |
| Status words | Vast's `actual_status` and `intended_status` strings are read in several places | `vast.py`, `preemption.py`, `box.py` |
| GPU memory | Hard-coded for 4 classes; an unknown class counts as 1e9 GB, so it always "fits" | `charter_quote.py:416` |
| GPU speed guess | `EFFECTIVE_TFLOPS` for the same 4 classes | `s5_policy/charter.py` |
| Launch command | `torchrun_command` still runs `thorp run --project backend`; `Box.launch` runs `nothingup.cli train` | `compute_providers.py:283` |
| Azure GPU VMs | Prices hard-coded per SKU; no hire implementation | `compute_providers.py:85` |

**Interface**

```python
class GpuProvider(Protocol):
    name: str
    def search(self, spec: ClusterSpec, terms: dict, avoid: set[str]) -> list[Offer]: ...
    def hire(self, offer: Offer, image: str, disk_gb: int, label: str, ssh_key: str) -> str: ...
    def status(self, ref: str) -> InstanceStatus: ...  # provisioning | running | preempted | gone | failed
    def ssh_route(self, ref: str) -> tuple[str, int] | None: ...
    def release(self, ref: str) -> None: ...  # idempotent: gone counts as success
    def list_labelled(self, prefix: str) -> list[InstanceInfo]: ...
    def charges(self, since: float) -> list[Charge]: ...
```

**Steps**

1. Define the interface and a normalised `InstanceStatus`, and make Vast the first adapter (mostly a move of `vast.py`).
2. Add `provider` and a text `instance_ref` to `s3_spend_events`, keeping `instance` for history. Key avoid lists by provider and machine.
3. Route `sail`, `attach`, the audit, the warm pool and the preemption checks through the interface.
4. Read GPU memory from offers (`gpu_ram` on Vast), move speed guesses into a table keyed by provider and class, and refuse unknown classes instead of assuming they fit.
5. Fix or remove `torchrun_command`, so `Box.launch` is the one launch path.
6. Write a contract test suite every adapter must pass against a fake market: hire, label, status changes, idempotent release, listing, and stray release after an unanswered hire.
7. Failover: when the Vast lane has no offer within terms, or the breaker has paused it, quote the next provider under the same budget gate.

**Done when**

- [ ] The existing fake-market tests pass through the interface.
- [ ] A second adapter, for example RunPod, passes the contract suite.
- [ ] A spend row records a provider and a string instance id.

## 11. Fail fast on hosts that can't pull the image

A host that can never pull the box image is waited on for the full 15 minutes, because the wait for `running` reads the instance's state but not its status message. In production, 32 hires ended as `lost`, with pull failures among the main causes, and 7 hedge pairs both ran out the 900 s limit. Effort S.

**What happens**

- `wait_running` (`vast.py:291`) and `first_running` (`charter_quote.py:382`) give up early only on `exited` or `offline`. Vast's `status_msg` is used only to word the timeout error.
- In production, hosts that failed within seconds were still waited on for 900 s: hosts in mainland China that can't reach GHCR (`外部镜像源未获授权`, "external registry not authorised"), and unverified hosts stuck retrying one image layer.
- Production runs with `verified: false` and a 100 Mb/s floor on the host's line. S5's own note says unverified hosts run 20 to 40% over their sticker price, against 3 to 13% for verified ones. At 100 Mb/s a 12 GB image takes about 16 min, longer than the limit.
- A host with the image already cached reached SSH 19 s after hire, so good and bad hosts differ by a factor of about 50.

**Fix**

1. Read `status_msg` on every poll. Release at once on a fatal message (`unauthorized`, `denied`, `manifest unknown`, `no space left`, and the registry-blocked message above), record the cause, and avoid the machine.
2. Release a host whose status message hasn't changed, or keeps repeating `Retrying`, for 3 min.
3. Turn `verified` back on, or exclude hosts by location where GHCR is blocked, and raise `min_inet_down_mbps` to 500 for the 12 GB image.
4. Feed pull times and pull failures into finding 6's host record, so hosts that pull fast are preferred.

**Done when**

- [ ] A fake host reporting a registry error is released within 30 s, and its machine is avoided.
- [ ] A host stuck retrying for 3 min is released before the 15-min limit.
- [ ] Time from hire to SSH is recorded per machine.

## 12. Store, run-state and terms integrity

Small defects in how a box finds its stores, how a finished voyage is recorded, and what the charter terms hold cost whole hires and hide results. Each was hit in production, and each is cheap to fix. Effort S.

**Store configuration**

- Azure's `download_file` (`kernel/object_store.py:257`) opens the local file before the download starts. A missing object leaves a 0-byte file, and the next attempt fails to parse it (`JSONDecodeError` on `manifest.json` in production). Download to a temporary name, rename on success, delete on failure.
- The two stores are looked up in opposite orders. Megashard fetching in `kernel/train_mlx.py:442`, the entry point CUDA runs use too, tries `NOTHINGUP_OBJECT_STORE` first, while `kernel/train_common.py:135` prefers `NOTHINGUP_SHARD_STORE`. Pointing the object store at a runs container sent manifest reads there, which returned 404. Use one order everywhere: the shard store first for shards.
- A store permission fault (a SAS without write or delete) surfaced in `store_check` only after a GPU was hired and booted. Check read, write and delete on both stores when the coordinator starts and before each hire, and keep the Vast lane closed while the check fails.

**Run state**

- A voyage is recorded as `came in unfinished` when its run record isn't `finished` after the last pull (`charter.py:1037`). That record comes from folding the box's ledger, so a ledger that isn't found makes a finished voyage read as unfinished. In production, 3 arms that trained about 2 billion tokens each were recorded this way, and two folded no metric rows until the ledger path was fixed in commit `1795473`.
- Production also showed healthy arms, still training, with `fleet.run_state` at `failed` and reason `sailing`.
- Add an end-to-end test on the fake market: a completed voyage ends with its run state `finished`, metrics up to its last step in Postgres, and a committed checkpoint in the bucket (finding 2).

**Charter terms**

- `_carry_box_env` (`charter.py:759`) passes only keys in `BOX_ENV_KEYS` (`charter.py:752`), all `NOTHINGUP_*`. Production's `box_env` holds legacy `THORP_*` keys, so each hire logs them as "not allowed, left off" and their tuning never reaches the box. Rename them, and refuse unknown keys when the terms are saved rather than at each hire.
- `box_image` (`charter.py:335`) falls back to the terms' `image` when GHCR is unreachable. Production's is a CUDA 12.4 image, under the 12.8 floor, so the fallback would boot a box that can't run the lock's torch. Remove the override, and check any image against `min_cuda` when the terms are saved.
- Review `keep_box_min`: at 45 min in production (15 by default), each finished voyage can leave a box idle three times as long waiting for the next.

**Done when**

- [ ] A failed download leaves no file behind.
- [ ] The coordinator keeps the Vast lane closed while a store check fails.
- [ ] The end-to-end test passes for a completed voyage.
- [ ] Saving terms with an unknown `box_env` key, or an image under the CUDA floor, is refused.

## Roadmap

Start with the four changes production says cost the most: restarts, checkpoint integrity, the copy home and doomed hosts. The provider interface comes last, once Vast runs with nobody watching.

1. **Phase 1, stop the leaks** (2 × M + 2 × S, 2 to 8 days): 1 Survive restarts · 2 Commit-safe checkpoints · 5 Bucket-only checkpoints · 11 Fail fast on bad pulls.
    - Gate, deploys harmless: voyages re-attach; a box is released once its final checkpoint is committed.
2. **Phase 2, run unattended** (3 × S + S–M, up to 6 days): 12 Store, run state, terms · 3 Retry Vast API errors · 4 At-sea watchdog · 9 Alerts reach a person.
    - Gate, unattended: finished voyages land as finished; stalls and orphans page a person.
3. **Phase 3, cheaper and faster** (2 × M + S, 2 to 7 days): 7 Faster fit-out · 6 Risk-aware host choice · 8 Time-based checkpoints.
    - Gate, measured: median setup over 20 hires against the 6.4-min baseline.
4. **Phase 4, second provider** (L, 1 to 2 weeks): 10 Provider interface.

Dependencies only run downwards, or within a phase. Finding 5 needs finding 2's commit manifest, so 2 lands first in phase 1; 8 needs it too, and 6 prices in 8's checkpoint interval. Finding 9's money alarm reads finding 1's leases. A gate passes when its findings' Done when items are ticked.

## Evidence: verified and inferred

Two findings were reproduced locally, the code behind findings 11 and 12 was checked line by line, and production figures come from the review of 16 Dec.

| Finding | How it was established |
| --- | --- |
| 1 | Code reading; production: 23 hires ended by rollouts or recalls, 14 cleaned up afterwards |
| 2 | Reproduced locally with a `file://` bucket |
| 3 | Reproduced locally with a fake transport |
| 5 | Code reading; production: 3 finished arms idled 5.7 to 9.2 min pulling home |
| 11 | Code: `wait_running` never reads `status_msg` until it gives up (`vast.py:298`); production: 32 lost hires, 7 hedge pairs timed out |
| 12 | Code: the non-atomic download, the opposite store orders, the `box_env` filter and the image fallback; production: the failures in the finding |
| 4, 6, 7, 8, 9, 10 | Code reading only |
| Production figures | As reported by the review; not re-queried |

All 108 hires in the 48 hours cost $12.17, so the waste is mostly hours of wall time rather than dollars.

| Spend-log outcome | Hires | Spend (USD) | Average setup (s) | Main causes reported |
| --- | --- | --- | --- | --- |
| released: hedged (other box up first) | 33 | 0.90 | 209 | Hedging as designed, slowed by pulls on unverified hosts |
| released: lost | 32 | 2.19 | 578 | Image pull timeouts, GHCR blocked, Azure Files faults, a store permission fault |
| released: reconciled or rollout cleanup | 14 | 0.00 |  | Hires left behind by container restarts |
| released: failed (exit 1) | 9 | 0.98 | 644 | Out of memory before a fix, a shell syntax bug, SMB locking |
| released: recalled (SIGTERM) | 9 | 1.00 | 768 | Container rollouts and manual recalls |
| released: hedged (released with pair) | 7 | 0.78 | 901 | Both boxes hit the 900 s boot limit |
| released: came in unfinished | 3 | 5.83 | 370 | Finished arms recorded as unfinished; 341 s average trip home |
| released: slow host | 1 | 0.49 | 847 | An RTX 5090 at 43k tokens/s against 98k expected |
| preempted | 0 | 0.00 |  | Production hires on demand only |

In the spend log, `released: lost` is the status a charter's own release carries when the voyage ended on an error it didn't classify (`charter.py:821`). It is separate from the `lost` run state that `_adopt` writes after a restart.

The reproduction script below runs from the `nothingup-engine` folder with `.venv/bin/python`. Its two checks can become the first regression tests for findings 2 and 3.

```python
import json, os, tempfile
from pathlib import Path

# 1. one transient API blip during wait_running
from nothingup.viable.s1_operations import vast as V
calls = {"n": 0}

def flaky(method, path, body=None, query=None):
    calls["n"] += 1
    if calls["n"] == 2:
        raise V.VastUnreachable("GET /api/v0/instances/1/: ConnectError: simulated blip")
    if calls["n"] < 4:
        return {"instances": {"actual_status": "loading"}}
    return {"instances": {"actual_status": "running", "ssh_host": "h", "ssh_port": 22}}

try:
    V.Vast(transport=flaky).wait_running(1, timeout=900, every=0, sleep=lambda s: None)
    print("1. OK")
except V.VastError as e:
    print(f"1. BUG: {type(e).__name__}: {e}")

# 2. resume from a half-uploaded cloud checkpoint
td = Path(tempfile.mkdtemp())
os.environ["NOTHINGUP_DATA"] = str(td / "home")
bucket, rid = td / "bucket", "r" * 40
good, half = (bucket / "checkpoints" / rid / s for s in ("step-100", "step-200"))
for d in (good, half):
    d.mkdir(parents=True)
for f in ("model.safetensors", "optimizer.safetensors"):
    (good / f).write_bytes(b"x")
(good / "state.json").write_text(json.dumps({"step": 100}))
(half / "model.safetensors").write_bytes(b"x")  # the optimizer never landed
(half / "state.json").write_text(json.dumps({"step": 200}))

from nothingup.kernel import object_store, train_common as T
from nothingup.kernel.step_torch import _maybe_pull_cloud_checkpoint
store = object_store.open_store(f"file://{bucket}")
pulled = _maybe_pull_cloud_checkpoint(rid, store, log=lambda *a: None)
print("2. pulled:", pulled and pulled.name, "usable:", T.latest_checkpoint(rid))
```

Output on 16 Dec 2026:

```
1. BUG: VastUnreachable: GET /api/v0/instances/1/: ConnectError: simulated blip
2. pulled: step-200 usable: None
```

**Open questions**

- Why did a single orphan block the Vast lane with `max_instances` at 5? `ship_out` holds the lane only once 5 hires are out.
- What set `fleet.run_state` to `failed` with reason `sailing` on arms that were still training?
- How often does a warm box sit out the full 45 min with no voyage to take it?

## Code index

Every file the findings touch, with the findings that change it. Module paths are under `nothingup-engine/src/nothingup/`; the last four rows are under `nothingup-engine/`.

| File | Role | Findings |
| --- | --- | --- |
| `cli.py` | Coordinator command and its signal handling | 1 |
| `kernel/object_store.py` | Bucket sync, downloads and the background checkpoint uploader | 2, 5, 12 |
| `kernel/step_torch.py` | Cloud checkpoint pull on resume | 2 |
| `kernel/train_common.py` | Checkpoint lookup and schedule, shard store lookup | 2, 8, 12 |
| `kernel/train_mlx.py` | Training entry point, CUDA runs included; megashard fetch | 12 |
| `kernel/trainer.py`, `kernel/train_torch.py` | Save, upload queue, resume | 2, 8 |
| `viable/compute_providers.py` | Provider protocol, Azure VM prices, launch command | 10 |
| `viable/records.py` | Spend event schema | 10 |
| `viable/run_state.py` | Run states written to Postgres | 12 |
| `viable/s1_operations/box.py` | SSH, rsync, environment sync, launch, polling | 7 |
| `viable/s1_operations/charter.py` | Voyage from quote to release, rehire loop, fit-out, box image, box settings | 1, 3, 4, 7, 12 |
| `viable/s1_operations/charter_poll.py` | Watch at sea, pulls home, attach, release | 1, 4, 5 |
| `viable/s1_operations/charter_quote.py` | Plan, quotes, avoid list, offer type, hedging, memory fit, hedged wait | 3, 5, 6, 10, 11 |
| `viable/s1_operations/preemption.py` | Preemption detection and rehire budget | 4 |
| `viable/s1_operations/sea_trial.py` | Speed verdict, GPU checks, pass trial | 4, 7 |
| `viable/s1_operations/vast.py` | Vast REST client: search, hire, show, wait, release | 3, 4, 10, 11 |
| `viable/s1_operations/warm.py` | Warm pool: keep, reuse, reap | 1, 10 |
| `viable/s2_coordination/charter.py` | Berth locks (local `fcntl`), run notes | 1 |
| `viable/s2_coordination/lane_daemon.py` | Spawns each charter in its own session | 1 |
| `viable/s2_coordination/lanes.py` | Adopt, lane holding (`ship_out`), breaker, orphan report | 1, 3 |
| `viable/s2_coordination/notifier.py` | Alerts to Postgres, a log file and macOS | 9 |
| `viable/s3star_audit/charter.py` | Orphan and ghost audit, orphan release | 1 |
| `viable/s3star_audit/sweep.py` | Liveness, audit and queue checks | 1, 9 |
| `viable/s4_intelligence/hires.py` | Setup times and failure rates from history | 6, 7 |
| `viable/s4_intelligence/market.py` | Quote pricing | 5, 6 |
| `viable/s5_policy/charter.py` | Charter terms and defaults | 1, 6, 10, 11, 12 |
| `infra/main.bicep` | Container Apps, grace period, autoscale rule | 1 |
| `scripts/deploy_azure.sh` | Deploy; rolls the coordinator | 1 |
| `Dockerfile.cuda` | Box image | 7 |
| `.github/workflows/cuda-image.yml` | Box image build and tags | 7 |

## Implementation status

All twelve findings are implemented on the branch `audit/vast-resilience`, one commit each (findings 3 and 11, and 4 and 9, share a commit). The suite has 443 tests (459 with `NOTHINGUP_TEST_PG` set, which also runs the lease, alert and spend-log SQL on Postgres). Nothing here has run against a real Vast.ai instance, a real Container Apps rollout, or a built image: the code is tested against fakes, and the SQL, the migrations and the Bicep were run against a local Postgres and `az bicep build`.

| Finding | Commit | State |
| --- | --- | --- |
| 1. Survive coordinator restarts | `12ca9a7` | Done. Needs the migration, the Bicep deploy and an operator decision on `auto_release_orphans` |
| 2. Commit-safe checkpoints | `1d91948` | Done |
| 3. Retry brief Vast API errors | `d0a8ad1` | Done |
| 4. At-sea watchdog | `ae3c239` | Done |
| 5. Bucket as the only checkpoint path | `b9fff77` | Done; the rsync remains the fallback when the bucket cannot stand in |
| 6. Prefer proven hosts, price in risk | `754bd05` | Done |
| 7. Faster fit-out | `de60116` | Tags, CI and image contents done. SSH multiplexing and the overlapped cargo are off by default (`ssh_multiplex`, `overlap_cargo`). The slim image is built on demand and not used |
| 8. Time-based checkpoints | `7b8b8cc` | Done |
| 9. Alerts that reach a person | `ae3c239` | Done; needs an email address, webhook and heartbeat URL in the deploy parameters |
| 10. One interface for every provider | `e4cf759` | Interface, contract, spend-log columns and launch command done. Failover is wired through the `providers` term but is not end to end and stays inert while it is `["vast"]`: quoting does not catch a Vast outage, the lane gate and `NoKey` assume a Vast key, `GpuProvider.status()` has no callers, `int(instance)` remains in `charter.py`, `charter_poll.py` and `warm.py`, and KEDA's scale query is not keyed by provider. The audit, orphan report, re-attach and billing fold now read Vast's ships only (`d8291d1`); the warm pool still reads Vast's records directly |
| 11. Fail fast on bad pulls | `d0a8ad1` | Done in code; the production terms below are not changed |
| 12. Store, run-state and terms integrity | `73b9d8a` | Done in code; stale terms below are not changed |

Defects found while implementing, beyond the audit:

- `charter.Vast` did not exist, so the coordinator's orphan check and the S3* sweep's audit step raised `AttributeError` on every run. No orphan alert could ever have fired.
- `thorp charter audit` called `s3_control.charter.orphans`, which does not exist, and printed an empty list.
- `run_state.state_of` read the `sailing` status the charter writes mid-voyage as `failed`, so the sweep marked healthy runs failed.
- The coordinator's image held neither `uv.lock` nor `Dockerfile.cuda`, so both box-image tags were `None` in Azure.
- `compute_providers.torchrun_command` and every provider's `launch_command` were unused and still named the retired `thorp run --project backend`.

### What an operator must do

1. Run the migrations in order: `r5a6b7c8d9e0` (berth leases), `s6b7c8d9e0f1` (alert dedupe), `t7c8d9e0f1a2` (spend-log provider and instance reference). All three are idempotent and were applied to a local Postgres.
2. Deploy `infra/main.bicep`: the scale rule now counts ships still out, and a `thorp-coordinator-sweep` job runs every 5 minutes. Optionally set `alertEmailTo`, `alertWebhookUrl` and `heartbeatUrl`.
3. Review the production terms; none was changed from here:
   - `verified` is `false` (set 22 Nov): unverified hosts are hired.
   - `min_inet_down_mbps` is 100: a 12 GB image can take over 15 minutes to pull. 500 is the audit's figure.
   - `box_env` holds legacy `THORP_*` keys that a box drops: rename them to `NOTHINGUP_*`.
   - `image` is a CUDA 12.4 image under the 12.8 floor: `terms()` now ignores it, and removing the override is cleaner.
   - `keep_box_min` is 45: three times the default.
   - `terms_problems()` lists these.
4. Turn on `auto_release_orphans` only after a deploy has shown re-attach working: the audit now releases only ships past their deadline plus 15 minutes.
5. Try `ssh_multiplex` and `overlap_cargo` on one voyage before leaving them on.
6. Push to `main` to publish the `cuda-<hash>` tag (the workflow runs when `Dockerfile.cuda` or the tag module changes), then run it by hand with `slim` to compare image sizes.
