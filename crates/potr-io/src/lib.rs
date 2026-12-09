//! potr-io: INRIA 3DGS PLY, COLMAP sparse models, INRIA `cameras.json` / `cfg_args`,
//! dataset views with INRIA's resolution rules and train/test split, image loading.

pub mod cameras_json;
pub mod colmap;
pub mod dataset;
pub mod frame;
pub mod model;
pub mod ply;

pub use dataset::{
    colmap_views, colmap_views_with_images, derived_folder_size, images_folder_factor, json_views,
    json_views_derived, llff_split, load_image, blender_views, dataset_split, is_blender, load_blender_image, load_view_image, save_png, Resolution, Split, SplitKind, View,
};
pub use model::{
    model_extras, parse_cfg_args, resolve_model, resolve_model_iteration, EXPECTED_ITERATION, sidecar_paths, write_sidecars, CfgArgs, ModelPaths,
};
pub use ply::{read_ply, write_ply};
pub use frame::FrameSpec;
