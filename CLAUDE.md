# potrgs: notes for Claude

Faithful Vulkan/wgpu (no CUDA, headless) Rust re-implementation of the POTR 3DGS
compression paper. Read these in order before doing anything:

1. `docs/HANDOFF.md`: current state, verified numbers, open items, next steps.
2. `SPEC.md`: what is being built, the equation → module map, and the milestones
   with their exit criteria.
3. `docs/decisions.md`: every interpretation and project choice (binding). Add an
   entry for every new choice.

## Working rules

- **Subagent-driven development** (the user's explicit preference): give each
  milestone task to an implementer subagent with a self-contained brief, then run an
  independent reviewer subagent against SPEC.md, decisions.md and the exit criterion.
  The main session coordinates, verifies the reviewer's claims and reports to the
  user.
- **Phase 1 is reproduction only.** Make no change that alters results until
  Table I matches. Speed-ups that keep results identical are fine.
- **Re-check parity after any renderer change.** Truck eval must give PSNR 24.989 and
  SSIM 0.8750. On the original RX 6600 the render checksum is `069f6503d2ae57d1`.
- **Ask the user before downloading datasets**, unless they already approved it in
  the session.
- Commit only when the user asks.
- The paper text is in `docs/reference/potr.txt` (gitignored; `scripts/fetch_data.sh`
  creates it).
