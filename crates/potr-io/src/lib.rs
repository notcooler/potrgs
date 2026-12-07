//! potr-io: INRIA 3DGS PLY, COLMAP sparse models, INRIA `cameras.json` / `cfg_args`,
//! dataset views with INRIA's resolution rules and train/test split, image loading.

pub mod cameras_json;
pub mod colmap;
pub mod dataset;
pub mod model;
pub mod ply;

pub use dataset::{
    colmap_views, colmap_views_with_images, derived_folder_size, images_folder_factor, json_views,
    json_views_derived, llff_split, load_image, save_png, Resolution, Split, SplitKind, View,
};
pub use model::{parse_cfg_args, resolve_model, CfgArgs, ModelPaths};
pub use ply::{read_ply, write_ply};
