Follow up exact source-only review4fcea3fa-5714-4c2e-9843-1aee8c3f387c. Read
the corrected three source files and initial_review.md in this new source-only
cwd. Read/Glob/Grep only; no execution, outside files, payloads or edits.

Codex reproduced/addressed both blocking defects and the bounded should-fix
items. Local state/alert/receipt writes are best-effort and use unique cleaned
temporary files. Capture names are per alert/attempt in append mode; failed
capture opens fall back to DEVNULL so queueing is still attempted. Primary
failure/terminal reads are independent of auxiliary progress/guard-state reads;
auxiliary corruption cannot mask a valid primary outcome. Model exit while the
guard remains alive has its own pending kind, never called model failure.
Timeout is notification_outcome_unknown, with no blind retry. Definite queue
failures get at most three spaced attempts with the same alert id. The prompt
explicitly requires independent physical-completion validation, checks still-
running processes after native failure, and says pending guard/watch expiry
alone is not model failure. --once does not publish a live state or notify;
lock contention is explicit. Both elapsed monotonic time and an absolute UTC
deadline bound the42h polling period (bounded queue finalization follows).

Ten tests and four subtests passed before the final additional absolute-clock
bound; final tests are rerun. They now exercise actual main-loop disk-write
failure without suppressing notification, auxiliary-corruption precedence,
--once, read-error grace, expiry, definite-failure retries and unknown timeout
status. Existing PID and atomic JSON controls remain. No physics or run files
change and no model can be restarted by this observer.

REAL notification route probe: installed codex queue --thread <this exact
existing thread> --message <read-only monitoring check> --resume returned0
and a real queued-message id. Resume warned this currently running conversation
already has an active writer. Delivery is therefore NOT yet claimed; the queued
probe asks the existing task to write a delivery acknowledgement when consumed.
The watch records only queue success, never delivery. Codex separately verifies
the persistent watch process and its growing heartbeat before reporting setup.

Return ACCEPT or concrete remaining bounded defects. Do not expand scope into
new task creation, different agent models, solver changes, cloud automation or
restarting a daemon/model. Report only; source-only review is not execution.
