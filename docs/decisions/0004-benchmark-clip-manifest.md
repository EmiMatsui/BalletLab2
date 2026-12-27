# 0004: Benchmark clip manifest

- **Status:** accepted
- **Date:** 2026-12-26

## Context

POS-03 needs a list of clips that may be used for benchmarks. The clips show real people and must
stay private, but results still have to be reproducible.

## Decision

- **Clips and `manifest.json` stay in `data/clips/`**, which Git ignores. Only the code and its
  synthetic tests are in the repository.
- **Reports use clip IDs only**, plus the manifest digest, which identifies the exact set of clips.
  IDs are never reused.
- **Dancers are `dancer-01`, `dancer-02` and so on.** Free text is rejected, so a real name cannot
  be entered there by mistake.
- **Permission is required for every clip.** Clips from someone else also need a note.
- **Size, duration, frame counts, damage and SHA-256 are measured**, never typed in. A changed or
  missing file fails the check.
- **Recording groups** mark clips from one session, so later data splits can keep them together.
- **Technique is optional** and is only the user's description, not a verified label.

## Consequences

- File names, techniques and permission notes are free text and may contain names. They must not be
  copied into reports.
- The coverage list is guidance. It does not block a benchmark, but with one dancer the results
  describe that person only.
