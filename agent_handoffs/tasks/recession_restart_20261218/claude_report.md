# Independent source reviews

All reviews used the local Claude CLI with Read/Glob/Grep only, a source-only
packet, an empty MCP configuration, a finite budget and 600 s wall allowance.
No terrain, forcing datasets, saved arrays or native logs were submitted.
Raw separate stdout/stderr, exact sessions, child births, file manifests and
genuine parent wait receipts remain in review01–review04 locally.

Review01 and review02 identified missing stage/preparation authentication and
incomplete guard/watch/evidence bindings. Codex corrected those before native
acceptance. Retirement now checks the default unblocked SIGTERM disposition
after the owner holds its model, and tolerates transient metadata read errors.

Review03 (session c6ca304e-7ec1-41f2-8b36-c06e28e97a4e) exited/reaped 0 after
159.79 s and reported no confirmed correctness blocker. It found four low
severity items:

- L1: guard/spec/plan binding. Added exact run-stage and plan equality checks,
  including each native proof's plan reference.
- L2: event-boundary race during retirement. Added a second accepted-prefix
  check on the held progress and refusal of any newly saved native failure.
- L3: lineage proof binding. Added parent-envelope SHA, epoch and original
  transition-parent checks. Both supplemental read-only proofs pass. The guard
  pins their generator and cold-stage launcher as well as both proofs.
- L4: a redundant parent argument comparison is not authentication. Accepted
  as a wording limitation; actual authentication remains the owning strict
  restart reader and its genuine rejection tests. No guard was relaxed.

Codex additionally found that the inherited guard requires the explicit native
entry string in its initial command. A narrow hash-bound dispatch wrapper adds
that validated marker and delegates to the unchanged preflighted cold launcher.
It neither imports model modules nor mutates simulation state. Review04 covers
this wrapper and the final review03 fixes. It exited/reaped 0 after 71.38 s
(session bc85ef9e-d94a-4cf6-99b1-e6009f519953) and found no blocker. Its final
low finding, missing equality between supplemental lineage proof checkpoints
and production checkpoints, was corrected with explicit source/target equality
checks. Codex checked those equalities against the actual local proof files.
Its six deployment conditions were verified against the actual inherited guard,
preflighted launcher, plan and proofs; retirement and idle-device evidence are
required at dispatch. Source review is not physical model acceptance.
