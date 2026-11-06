# Changes from the proposal

| Date | Change | Reason |
|---|---|---|
| 2026-11-06 | Using the public DABench dev set: 257 questions over 52 CSVs (not 603 / 124). Split by CSV: 77 dev, 180 held-out. | The DABench test set is not public. |
| 2026-11-06 | Pilot and model freeze moved from Nov 4 to ~Nov 9. | Repo setup took longer than planned. |
| 2026-11-06 | Pilot completed and worker model frozen on Nov 6 (planned Nov 4, then ~Nov 9). | Pilot failure rate (38%) was within the 25-60% target, so no model change was needed. |
| 2026-11-06 | Added replay (agentreplay/replay.py) and tests; capped error messages at 1,000 chars; pinned pandas<3 to match Colab. | Replay must reproduce recorded steps exactly; one pilot error message was 12,000 chars. |
