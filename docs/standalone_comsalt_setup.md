# Standalone COMSALT setup

MSL never includes COMSALT source, binaries, ZIPs or copied program trees in its
Git repository, installation package or case exports. Obtain Jasper's complete
ZIP separately and extract it outside MSL. Keep all supplied helper files together.

## Two fields on the calibration worker

Open a case → Wind parameters → Saved calibration → Run a new calibration for
this case → COMSALT — standalone MATLAB program. Configure:

1. **MATLAB command.** MSL discovers installed MATLAB executables; select one or
   browse on the worker. Install licensed MATLAB separately if none is found.
   MATLAB Runtime and Octave are not substituted.
2. **COMSALT main entrypoint.** Browse to the extracted **COMSALT_main.m**. The
   supplied v1.14 distribution uses this name. A different `main.m` can be located
   but remains unavailable until its actual function interface is supported.

Save setup, then click **Check installation**. Discovery and Save do not launch
MATLAB. Check starts MATLAB only to obtain its version/architecture and verify
JSON I/O; it never loads COMSALT or starts a calibration. A successful check
records an immutable receipt. Rechecking appends a fresh receipt.

These paths belong to the execution worker. A Mac/Windows laptop controlling
remote Linux needs MATLAB and COMSALT on the worker. This revision's job owner
runs on Linux/WSL; native Windows worker supervision is not qualified. On this
WSL worker the detected runtime is Windows MATLAB R2026b. WSL UNC paths for this
distribution and Windows drive paths are normalized to worker paths.

The user-selected default here is
`/home/okin/MAPLE/COMSALTv1.14/v1.14R/COMSALT_main.m`. Folder names alone never
establish support: MSL checks all 23 supplied MATLAB function content hashes.
Recognized original v1.14 is also supported regardless of its directory name.
Unknown/changed releases show the mismatching file and remain unavailable.

## Explicit campaign controls

Choose **Turbulence On or Off**; no setting is assumed. The choice reaches both
the author's impact-threshold search and the flux calls. Select an integer seed,
an initial threshold guess, native observation duration and at least two flux
fitting winds. Grain diameters are in µm, with all class fractions retained.
The default rows match the saved case; **Match current case** restores them
after overrides. Calibration edits do not edit the case.

The supplied reference fixes particle density at 2650 kg/m³, gravity at 9.8 m/s²
and its native 300 K air properties. These are displayed limitations; unsupported
density is refused. Mixtures use the existing comparison workflow's exact
discrete equal-density mass fractions, mass-weighted characteristic size and
native size/30 roughness. This is a dry bare reference, not the target terrain,
water or vegetation. Threshold integration retains the author's 0.0075 s
timestep and 0.001 m spacing; flux controls expose their own values.

**Prepare request** validates and saves immutable inputs, provenance and matches;
it never runs a model. **Run calibration** is a separate explicit action. A
matching completed result or active job is reused unless a separate repeat is
explicitly requested. Engineering allowances are saved per request/attempt and
do not force recomputation of an already usable matching calibration.

## Working copies, evidence and applicability

Each campaign gets an external job working directory under the worker's temporary
root, outside both the MSL checkout and case library. No original program file is
changed. Hashed adapters select the turbulence argument in the existing threshold
helper and supply the requested discrete PSD. For original v1.14, two output-loop
endpoints are corrected only in this copy, which must then match the recognized
v1.14R main file byte-for-byte. Threshold/transport/convergence algorithms remain
with COMSALT. MSL calls MAPLE's native Form B fitting API for C.

The job records external program hashes, actual MATLAB version, selected
turbulence, seeds, full grain mixture, resolved settings, worker implementation,
MAPLE fitting bundle and measured outputs. The driver checks the prepared MATLAB
version before invoking physics. No report is silently rebound after an update.

The GUI exposes whole-campaign/per-call wall allowances, process cleanup time,
host memory and output allowances. Cleanup may extend beyond the computation
allowance; standalone MATLAB requires at least 85 s to finish its bounded stop
and reap chain. Linux child address-space/file ceilings and sampled output guards
are distinct from Windows MATLAB's sampled process-tree working sets (shared pages can be
counted more than once). A stopped/failed campaign remains incomplete;
completed arm evidence and prior attempts are retained. Offline solver checkpoint
continuation is not exposed. Cancellation signals only the job's owned process
through its recorded guard. Closing the browser does not stop its owned job.

Standalone reports have their own schema and remain browseable with provenance.
**Current committed MAPLE does not accept this schema for native application.**
MSL does not relabel it as a legacy report or silently attach it as manual values.
The separate MAPLE native COMSALT engine is visible but unavailable until its
upstream campaign/report support is committed and qualified. Legacy native MAPLE
reports keep their existing authoritative preview/apply validation.

## Verification boundary

This GUI revision was checked with source review, pure native planning/bundle
preflight, real browser authoring/plant generation and bare MATLAB version/JSON
I/O/cancellation/deadline tests. No COMSALT or production calibration campaign
was launched during engineering. These checks do not establish scientific
calibration quality or qualify a new physical engine pairing.
