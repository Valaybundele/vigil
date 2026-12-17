# VIGIL configuration shared by the run_*.sh scripts.
#
#   CORRECTOR_BASE     corrector base model
#   CORRECTOR_ADAPTER  corrector LoRA adapter
#   OUTPUT_DIR         output directory
#   VIDEO_IDS_FILE     optional list of video ids
: "${CORRECTOR_BASE:?}" "${CORRECTOR_ADAPTER:?}" "${OUTPUT_DIR:?}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export BASE_MODEL_PATH="$CORRECTOR_BASE"

# vigil_args <frames per 0.5 s> <frame rate>
vigil_args() {
  ARGS+=(
    --frame_stride 4 --vlm_resize 1000 --correction_iou_threshold 0.5
    --sfd_wait_frames "$1" --sfd_poll_frames "$1"
    --neg_prompt_max_eff_iou 2.0 --assessor_max_eff_iou 2.0
    --corrector_model_path "$CORRECTOR_ADAPTER" --corrector_max_pixels 602112
    --min_context 2
    --corrector_verdict_logprob_min -0.10536051565782628
    --masks_output_dir "$OUTPUT_DIR/Annotations"
    --crop_dir "$OUTPUT_DIR/zoom_v3"
    --output_json "$OUTPUT_DIR/results.json"
    --tt_fps "$2"
  )
  if [ -n "${VIDEO_IDS_FILE:-}" ]; then
    ARGS+=(--video_ids_file "$VIDEO_IDS_FILE")
  fi
}
