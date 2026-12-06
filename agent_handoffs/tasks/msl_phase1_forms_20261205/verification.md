# Verification

Baseline: existing GUI27 passed,24subtests,67.41s; source-owned tests only, no simulation/GPU launch.

Implementation02:38 passed,34subtests,94.55s, no native skips (candidate_tests01.stdout/.stderr). Installed Windows Node syntax check exit0. Native metadata oracle:7 choice sets equal actual current committed source; snapshot/source identities recorded. Initial Edge6 controls/read-only-view checks passed. Expanded terrain browser checks reproduced same seeded terrain and changed terrain on height/newseed, compared prior/latest and selected runtime-only delta-elevation policy.

Browser02 capture race with the automatic initial preview corrected in test driver; not a native reproducibility defect. Browser03 incorrectly expected Save to stay enabled after saving; corrected to await saved revision. Browser04 targeted the underlying versions dialog when Inspect opened a second dialog; corrected to operate on the top dialog. Each failed attempt and screenshot stays under verification; these are harness corrections, not product fixes.

Independent Claude source01 REQUEST_CHANGES archived with submitted source hashes, bounded allowed tools, exact session/PID/birth, stdout/stderr and reaping. Source-only review, no execution claims. Corrections in implementation03 pending independent execution and review.

Prepared actual Edge drivers: browser_forms.js (native terrain, fixed/newseed, failed-preview retention, runtime-only policy, versions/variant, read-only YAML); browser_typed.js (flat native import transforms, original-source regeneration, string-list authoring, native true boolean defaults, soil shape/conversion/recovery, row214/nested and deep/mixed controls); browser_regressions.js (focused CtrlS, pending raw/scalar data across saves/uploads, mutation gating, laptop layout). Each uses its own disposable library and can run on a distinct owned loopback port;8765excluded. No actual saved user case or simulation payload is submitted to Claude.

Final candidate tests, final review, root installation, publication and live-worker checks pending.

## Final acceptance evidence

- `verification/candidate_tests04.stdout`:52 passed,36subtests,130.34s. No native skips.
- `verification/http_final02.stdout`:4passed,4.18s, including the newly added actual-HTTP numeric guard test;3tests overlap the full run. Total53distincttests.
- `verification/browser_final_forms03`:13actualEdgechecks pass (native deterministic/newseed terrain, regenerate/compare, failed preview, runtime-only policy, immutable versions/variant and read-only YAML).
- `verification/browser_final_typed04`:11actualEdgechecks pass (native flat import/original-source regeneration/default removal, string lists, native bool defaults, soil choices/shapes/collapse/recovery, actual keyboard blocked during delayed delete and restored entry reinserted, row214/late columns/nested controls, deep breadcrumb and mixed-list types).
- `verification/browser_final_regressions03`:8actualEdgechecks pass (focusedCtrlS, raw/scalar preservation during save/upload, native mutation gate/Escape and laptop layout).
- Actual browser:installed Edge158.0.4370.61, WindowsNode14 built-ins, no npm/install, GPU disabled for browser. Each worker owns a disposable library/port and was shut down; existing8765library was excluded throughout testing.
- Final source04 review ACCEPT, OS exit0/reaped, with its HTTP fixture condition resolved and passing.

Additional failed attempts retained: final_typed exposed the real short-list null append; source02 exposed the real R1 index race; source03 independently confirmed R2 whole-number float guards (also found/fixed by Codex). final_typed02 fixed-time waits were too short for YAML reparse; field helper now waits actual render/DOM replacement. final_forms02 used a wrongly escaped regular expression in the CDP harness; replaced with string path predicates. regression02 needed the close-event tick after repeatedEscape as in the original qualified harness; regression03 passes. A broad test-helper replacement accidentally made the wait poll recursively wait past the delayed operation; corrected in typed04, which tests the actual in-flight inert state and keyboard input. The new HTTP fixture initially omitted required files; corrected before the final4-test run.

These distinctions separate real product corrections from harness/test-environment corrections. Actual screenshots and synthetic generated payloads remain local, outside all Claude source packets.
