"""Public column order and split vocabulary of detection tables."""

from typing import Literal

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")
BOX_COLUMNS = ("bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br")
REQUIRED_COLUMNS = ("image_name", "image_path", "instance_label", *BOX_COLUMNS, "split")
PREDICTION_COLUMNS = ("image_name", "instance_label", "confidence", *BOX_COLUMNS)
CVETA_COLUMNS = (
    "image_name",
    "image_width",
    "image_height",
    "instance_shape",
    "instance_label",
    *BOX_COLUMNS,
    "task_id",
    "task_name",
    "job_stage",
    "job_state",
    "task_completed",
    "task_updated_date",
    "created_by_username",
    "frame_id",
    "split",
    "subset",
    "occluded",
    "z_order",
    "rotation",
    "source",
    "annotation_id",
    "confidence",
    "issue_text",
    "issue_state",
    "s3_image_path",
    "image_path",
    "attributes",
)

TASK_COLUMNS = (
    "source_index",
    "task_id",
    "task_status",
    "task_updated_at",
    "outcome",
    "job_id",
    "job_type",
    "start_frame",
    "stop_frame",
    "job_stage",
    "job_state",
    "job_updated_at",
)
