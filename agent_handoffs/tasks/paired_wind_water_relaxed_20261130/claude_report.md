# Claude implementation and independent review

The source-only CPU implementation was authored in session `30fdde4a-2f0a-4ece-9986-f80bf1815d5c`. Independent review reports are retained in `claude_review02.md`, `claude_gpu_review.md` and `claude_final_review.md`; the first report remains in `relax_review_stdout.json`. Every launch has its exact prompt, submitted-file manifest, source hashes, session/PID identity, separate stdout/stderr, exit and reaping receipt.

Review scope contained source and illustrative templates only. Actual terrain, generated forcing files, model arrays and raw model logs were not submitted. Root reproduced findings, made the bounded corrections and independently verified the accepted result. See `codex_review.md` for each disposition and `verification.md` for actual execution evidence.
