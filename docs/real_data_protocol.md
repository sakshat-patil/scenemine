# Real-data verification protocol

This repository does not contain nuScenes data, extracted frames, model weights, or a
hand-labeled gold set. The following is the protocol to use once the licensed data is
mounted; it is documentation, not a result.

1. Run `scenemine ingest-real` and record the row counts printed by the command.
2. Run `scenemine mine` for every spec. Save the candidate parquet and record candidate
   counts by `scenario_id`.
3. Resolve each candidate's representative image through its sample's `data[CAM_*]`
   token, then `sample_data.filename`. Do not publish or copy the image files.
4. Sample candidates across every spec, stratified by spec and by CLIP score quantile;
   include every candidate flagged by VLM. Keep the sampling seed and the sampled
   candidate keys.
5. A reviewer labels the exact candidate frame against the written spec: `1` only when
   the visual evidence supports the spec, otherwise `0`. Record one row in
   `scene_token,scenario_id,is_true`; adjudicate disagreements before computing metrics.
6. Use the same gold rows for CLIP-only, VLM-only, and CLIP+VLM predictions. Report
   `labeled_total`, `flagged`, `true_positives`, and precision (`true_positives / flagged`).
   If `flagged` is zero, report precision as unavailable, not zero.

Until these steps are run on real frames, this project has no measured real-data
candidate counts, verdicts, gold labels, or precision values.
