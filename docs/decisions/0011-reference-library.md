# 0011: Reference library

- **Status:** accepted. Storage moves to SQLite in REF-04.
- **Date:** 2026-12-26

## Decision

References live in `data/references/`: one list, `library.json`, and one file of poses per version.

- **Raw poses are stored, not features.** Features are measured again for every comparison, so both sides
  use the same version. The list records which pose model and measurement versions were in use.
- **The video is linked, not copied.** Comparison works without it. Only playback needs it.
- **Versions never change.** A newer recording becomes the next version, and the old one stays. To
  correct a wrong camera view, remove the reference and add it again.
- **The label is optional** and is only what the user calls it. The app has not recognized or checked it.
- **A reference is personal unless an expert approval is recorded.** Approval says who agreed that it is a
  good example. It does not turn differences from it into mistakes.
- **References are not recognition examples.** Those come in Phase 4 as a separate collection with its own
  choice, so storing a reference never teaches the app a label.
- **Permission must be confirmed**, with a note when the recording is someone else's.
- A video in which no dancer is found is refused. IDs are never reused.
- Stored poses are checked against a fingerprint before use, and cannot contain code.

## Results

Poses from MediaPipe and RTMW for a 48-frame test clip came back identical after saving, at 38 KB and
49 KB instead of 308 KB and 558 KB as text.

## Consequences

- Poses from different models are different versions and must not be compared with each other. REF-03
  enforces this, together with the camera view.
- Removing a reference deletes its poses at once. Comparisons that used it will need handling in REF-04.
- The list is for one user and one command at a time.
