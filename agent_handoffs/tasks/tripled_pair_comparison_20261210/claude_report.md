## Actual source-only reviews

The delegated movie task used exact frozen source packets and Read/Glob/Grep tools only. No saved model state, history, forcing dataset, native result, raw simulation log or movie was submitted to Claude.

Review 01 closed and genuinely reaped with exit 1 after 178.37 seconds because of `connection_failed/EAI_AGAIN`; it used zero API tokens. It was a connection failure, not a review rejection or quota error. The bounded host retry, review 02 (session `a528bc7f-522c-4681-8c21-c9ff92d75282`), closed with exit 0 after 117.66 seconds and identified one MEDIUM display defect: raw wind IDs in null-period movie captions.

The fix changes display labels only to `null_1 (zero wind)` and `null_2 (zero wind)`, with null phase wording. Native IDs, saved states, exact clocks, causal frame mapping, completion gates and publication remain unchanged. Review 03 (session `95927808-7589-40d6-b32c-5122db52b0fa`) closed and genuinely reaped with exit 0 after 40.78 seconds: `ACCEPT`, no findings. Root inspected the actual saved report and independently confirmed the narrow diff.

Exact submitted source manifests, actual command/session/PID/start records, raw separate stdout/stderr, closed wait receipts and finding disposition are under `movies/`. Renderer source SHA-256 is `59f24a3c128ef008e99b6f184fdd0c1ac529a4b3d5e94b6c2b08b36e577dcc36`; the frozen local movie plan SHA-256 is `603a8f75a6bbf219a1b78e917bfc8ce3cc62b79d9f3d2cc2717fedf112981491`.

Source acceptance does not claim successful rendering; real CPU media verification remains a separate gate.
