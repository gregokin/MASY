Implement a bounded SERIAL successor controller, SOURCE ONLY, in cwd.
User explicitly requests null-water-null-water automatically AFTER the currently
running donor water2 truly completes, using the newly accepted current-upstream
integration branch. Another writer (Codex) prepares source/runtime/input files
and launch/qualification helpers in the parent task; you are sole writer of
serial_controller.py, test_serial_controller.py and implementation_report.md
in this source-only directory. No outside files, shell, execution, Git, GPU,
agents, datasets, actual simulation arrays/logs or physics changes. References
are source-only accepted prior supervisor/queue/watcher/current-runner modules.
Do not mutate any reference. Use stdlib only; leave uncommitted.

Controller scope:
1. It NEVER signals, attaches to, restarts or changes current A. Poll its fixed
   guard-exit and model result files. Before any successor command require:
   exact expected current identities (PID/start births, no PID-reuse confusion),
   real guard success/complete/physical_completion_claimed true, model exit0,
   reaping.verified true, sources_unchanged_at_exit true, no violations,
   model result complete+physical_complete true, four accepted event ids in
   wind1/water1/wind2/water2 order, matching configured old source-lock and input
   hashes, and closed native accounting-epoch sediment budget. Old A is a
   wind2 recovery, so its covers_full_prefix=false is TRUTHFUL and must not be
   falsely required true. No previous wind or water is replayed. Require both
   old model/guard births gone before starting. If A fails, stop and notify;
   never interpret rain-off, quiet, a limit, a stale file or exit0 alone as done.
2. Only selected physical GPU1 UUID may run, in series. Fresh nvidia-smi check
   immediately before preflight and full B guard launch, preserving other jobs;
   if busy, wait boundedly. No other-device fallback. No environment install.
3. Require a Root-written acceptance/config containing exact source/control
   hashes, immutable source lock/input manifest refs, fixed paths and commands.
   Verify hashes before every dispatch. Config file itself is externally hashed
   on the controller command line; baseline and run-owned atomic receipts stay
   in this task. One controller lease; refuse duplicate armed/running launch.
4. AFTER A succeeds/reaps, run a declared bounded checkpoint-only current B
   preflight command (no transport). Genuine current native loader/initializer,
   SAME original avalanche-relaxed full bed; no source guard bypass. The old
   v1 genesis is a native clock0 initialization holder, not a migrated active
   checkpoint. A separate declared bounded validation command must succeed
   and publish a hashed validation receipt: no physical event, next cursor0 /
   wind1, time0, initial full-holder digest bitwise equal to original A, same
   soil config/domain/forcing, new current profile/source pair. Do not load
   saved arrays yourself. Codex owns this validation helper and actual data.
5. Only then start the FULL four-event null scenario with the UNCHANGED accepted
   reference supervisor in spawn mode. Root supplies exact command/config and
   launcher; Root's B launcher refuses if no matching validation receipt. Both
   nulls are genuine2h zero wind (12x10min alternatingSE/SW); rain600s360mm/h
   plus genuine recession. No plants. Guard gives40h PER EVENT, original resource
   limits, not a whole-scenario40h ceiling. Controller cannot grant completion
   or change timing/physics. Retain a recoverable accepted boundary on failure.
6. Record actual owned preflight/validator/B-guard PID/start, separate raw
   stdout/stderr, bounded outputs, exit/reaping and every state transition.
   Waits <=30s and notify same existing Codex thread via the locally supported
   `codex queue --thread UUID --message TEXT --resume` (no model override).
   Queue success is not delivery; source-only probe already demonstrated this
   thread's actual consumption path, but do not invent receipts. Notify on
   A failure, preparation/preflight/validation failure, B launch/failure/end.
   Small output/capture failures must not suppress notification. All payloads
   remain local; prompts carry only state and local paths. No mail/Slack.
7. Watch B to terminal guard outcome, then verify its native result and exact
   four-event completion/reaping/source/input identity before saying complete.
   On completion queue a follow-up for requested movies/export comparison.
   Do NOT directly run the old comparison: A's prefix accounting is a new epoch
   and its water1 audit lives in the original run. Future Root must combine
   authenticated original water1 and new water2 audits once, splice A history
   only through original wind2 then new water2, compare B, and record the user's
   requested version difference. No unapproved A rerun or new solver choice.
8. Bound waiting for current A by48h, preparation by configured900s/300s, and
   B monitoring by4x40h plus bounded initialization/finalization overhead;
   report observer expiry honestly, never kill or claim completion on expiry.
   Handle cancellation by stopping only observer-owned preflight/validator
   children if needed, preserving a running simulation/guard (do not SIGSTOP
   or kill model groups). Avoid detached orphans: actual supervisor owns B.

Prefer a compact config-driven observer/dispatcher reusing existing reviewed
controls. Tests should exercise the actual completion gates, source/hash
refusals, failed A no launch, busy GPU no launch, preflight failure no B,
validator refusal/no receipt no B, exactly-once dispatch, B failure vs completion
and preservation of foreign PID births. Use synthetic metadata/temp files and
injected harmless commands, no copied physics or fake native completion tests.
Report proposed config schema with a SOURCE-ONLY illustrative template and any
question/limitation. Tests are NOT executed by you. Stop after the bounded
implementation; Codex independently reviews and runs checks before arming.
