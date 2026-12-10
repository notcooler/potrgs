//! `potr-gui`: a small desktop front end for the `potr` CLI (D-GUI). It builds the
//! command line, runs `potr` as a subprocess and shows its output, the results and
//! side-by-side preview renders. All compression work stays in the CLI.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod parse;
mod runner;

use eframe::egui::{self, CornerRadius, FontId, Stroke, TextStyle};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("POTR")
            .with_inner_size([1100.0, 760.0])
            .with_min_inner_size([760.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native(
        "potr-gui",
        options,
        Box::new(|cc| {
            style(&cc.egui_ctx);
            Ok(Box::new(app::App::new(cc)))
        }),
    )
}

/// Flat, roomy widgets with rounded corners, for both themes.
fn style(ctx: &egui::Context) {
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(12.0, 5.0);
        s.spacing.interact_size.y = 26.0;
        s.spacing.slider_width = 220.0;
        let w = &mut s.visuals.widgets;
        for v in [
            &mut w.noninteractive,
            &mut w.inactive,
            &mut w.hovered,
            &mut w.active,
            &mut w.open,
        ] {
            v.corner_radius = CornerRadius::same(6);
        }
        w.inactive.bg_stroke = Stroke::NONE;
        w.hovered.expansion = 0.0;
        w.active.expansion = 0.0;
        s.visuals.window_corner_radius = CornerRadius::same(10);
        s.visuals.menu_corner_radius = CornerRadius::same(8);
        for (style, size) in [
            (TextStyle::Body, 14.0),
            (TextStyle::Button, 14.0),
            (TextStyle::Heading, 20.0),
            (TextStyle::Small, 11.5),
        ] {
            s.text_styles.insert(style, FontId::proportional(size));
        }
        s.text_styles
            .insert(TextStyle::Monospace, FontId::monospace(12.5));
    });
}
