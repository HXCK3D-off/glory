//! The window's look: Glory's own palette, the reference layout's shapes.
//!
//! Colours are lifted from the Android launcher's `Ui.java`, not invented:
//!
//! | use here              | value      | where |
//! |-----------------------|------------|-------|
//! | window ground         | `#08090A`  | `Ui.java:46` BACKGROUND |
//! | card / pane surface   | `#121516`  | `Ui.java:48` CARD |
//! | raised: fields, chips | `#191D1F`  | `Ui.java:50` CARD_HIGH |
//! | borders               | `#232829`  | `Ui.java:51` STROKE |
//! | row separators        | `#1E2325`  | `Ui.java:53` HAIRLINE |
//! | text                  | `#EDEFEF`  | `Ui.java:54` TEXT |
//! | muted description     | `#8B9399`  | `Ui.java:55` DIM |
//! | section labels        | `#5C6469`  | `Ui.java:56` FAINT |
//! | accent                | `#4CC85E`  | `Ui.java:57` ACCENT |
//! | accent, darker        | `#2C8F3F`  | `Ui.java:59` ACCENT_DEEP |
//! | text on accent        | `#06170A`  | `Ui.java:61` ON_ACCENT |
//! | warn / bad            | `#E3A63C` / `#E07070` | `Ui.java:62-63` |
//! | progress track        | `#2A2F31`  | `Ui.java:452`, `HudView.java:52` |
//!
//! Type and geometry follow the same file: section labels 11 px bold and
//! letterspaced (`Ui.java:191-195`), body 14 (`Ui.java:231`), caption 13
//! (`Ui.java:238`), row label 15 with a monospaced value (`Ui.java:287-304`),
//! card radius 18 with 18/16 padding (`Ui.java:136`, `181-182`), chips radius
//! 14 (`Ui.java:423`), the primary button radius 26 by 58 high (`Ui.java:600-613`),
//! ghost buttons radius 16 (`Ui.java:620`), and the switch's on-colour
//! `#74DF85` (`Ui.java:591`).

use eframe::egui;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Id, Rect, Response, Sense, Stroke, StrokeKind,
    Ui, UiBuilder, Vec2,
};

pub const BG: Color32 = Color32::from_rgb(0x08, 0x09, 0x0A);
pub const CARD: Color32 = Color32::from_rgb(0x12, 0x15, 0x16);
pub const RAISED: Color32 = Color32::from_rgb(0x19, 0x1D, 0x1F);
pub const STROKE: Color32 = Color32::from_rgb(0x23, 0x28, 0x29);
pub const HAIRLINE: Color32 = Color32::from_rgb(0x1E, 0x23, 0x25);
pub const TEXT: Color32 = Color32::from_rgb(0xED, 0xEF, 0xEF);
pub const DIM: Color32 = Color32::from_rgb(0x8B, 0x93, 0x99);
pub const FAINT: Color32 = Color32::from_rgb(0x5C, 0x64, 0x69);
pub const ACCENT: Color32 = Color32::from_rgb(0x4C, 0xC8, 0x5E);
pub const ACCENT_DEEP: Color32 = Color32::from_rgb(0x2C, 0x8F, 0x3F);
pub const ON_ACCENT: Color32 = Color32::from_rgb(0x06, 0x17, 0x0A);
pub const WARN: Color32 = Color32::from_rgb(0xE3, 0xA6, 0x3C);
pub const BAD: Color32 = Color32::from_rgb(0xE0, 0x70, 0x70);
pub const TRACK: Color32 = Color32::from_rgb(0x2A, 0x2F, 0x31);
pub const SWITCH_ON: Color32 = Color32::from_rgb(0x74, 0xDF, 0x85);

/// The dark style every widget inherits, so a default control is never the
/// default look.
pub fn install(context: &egui::Context) {
    let mut style = (*context.style()).clone();
    let visuals = &mut style.visuals;
    visuals.dark_mode = true;
    visuals.panel_fill = BG;
    visuals.window_fill = BG;
    visuals.extreme_bg_color = RAISED;
    visuals.faint_bg_color = CARD;
    visuals.override_text_color = Some(TEXT);
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
    visuals.selection.stroke = Stroke::new(1.0_f32, TEXT);
    visuals.widgets.noninteractive.bg_fill = CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, HAIRLINE);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(10);
    visuals.widgets.inactive.bg_fill = RAISED;
    visuals.widgets.inactive.weak_bg_fill = RAISED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, STROKE);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(10);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x22, 0x27, 0x29);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x22, 0x27, 0x29);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(0x35, 0x3B, 0x3D));
    visuals.widgets.hovered.corner_radius = CornerRadius::same(10);
    visuals.widgets.active.bg_fill = Color32::from_rgb(0x2A, 0x30, 0x32);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(0x2A, 0x30, 0x32);
    visuals.widgets.active.corner_radius = CornerRadius::same(10);
    visuals.window_corner_radius = CornerRadius::same(18);
    visuals.window_stroke = Stroke::new(1.0_f32, STROKE);

    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(14.0, 9.0);
    style.text_styles = [
        (egui::TextStyle::Heading, FontId::proportional(28.0)),
        (egui::TextStyle::Body, FontId::proportional(14.0)),
        (egui::TextStyle::Button, FontId::proportional(14.0)),
        (egui::TextStyle::Small, FontId::proportional(12.0)),
        (egui::TextStyle::Monospace, FontId::monospace(12.5)),
    ]
    .into();
    context.set_style(style);
}

/// A section label: the small, wide, grey capitals the app uses.
pub fn letterspaced(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for (index, character) in text.chars().enumerate() {
        if index > 0 {
            out.push('\u{2009}');
        }
        out.push(character);
    }
    out
}

pub fn section_label(ui: &mut Ui, text: &str) {
    section_label_colour(ui, text, DIM);
}

pub fn section_label_colour(ui: &mut Ui, text: &str, colour: Color32) {
    ui.label(
        egui::RichText::new(letterspaced(&text.to_uppercase()))
            .size(11.0)
            .strong()
            .color(colour),
    );
}

pub fn subsection(ui: &mut Ui, text: &str) {
    ui.label(
        egui::RichText::new(letterspaced(&text.to_uppercase()))
            .size(10.0)
            .color(FAINT),
    );
}

pub fn heading(ui: &mut Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(32.0).strong().color(TEXT));
}

pub fn subtitle(ui: &mut Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(15.0).color(DIM));
}

pub fn body(ui: &mut Ui, text: &str, colour: Color32) {
    ui.label(egui::RichText::new(text).size(15.0).color(colour));
}

pub fn caption(ui: &mut Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(13.5).color(DIM));
}

pub fn mono(ui: &mut Ui, text: &str, colour: Color32) {
    ui.label(
        egui::RichText::new(text)
            .font(FontId::monospace(13.5))
            .color(colour),
    );
}

/// A card: the app's radius and padding, with a hairline border.
pub fn card(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let frame = egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0_f32, STROKE))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(egui::Margin::symmetric(18, 14));
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui);
    });
    ui.add_space(12.0);
}

/// The accent card: one green line across the top, the app's own treatment for
/// the card a screen is about (`Ui.java:144-157`).
pub fn accent_card(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let rect_width = ui.available_width();
    let (outer, _) = ui.allocate_exact_size(Vec2::new(rect_width, 0.0), Sense::hover());
    let top = outer.top();
    let frame = egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0_f32, STROKE))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(egui::Margin::symmetric(18, 16));
    let response = frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui);
    });
    let rect = response.response.rect;
    ui.painter().line_segment(
        [
            egui::pos2(rect.left() + 12.0, rect.top()),
            egui::pos2(rect.right() - 12.0, rect.top()),
        ],
        Stroke::new(2.0_f32, ACCENT),
    );
    let _ = top;
    ui.add_space(12.0);
}

/// A warning card: the amber edge from `Ui.java:160-175`.
pub fn warning_card(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let frame = egui::Frame::new()
        .fill(Color32::from_rgb(0x1C, 0x17, 0x10))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(0x4B, 0x3B, 0x1D)))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(egui::Margin {
            left: 19,
            right: 16,
            top: 14,
            bottom: 14,
        });
    let response = frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui);
    });
    let rect = response.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height())),
        CornerRadius {
            nw: 14,
            sw: 14,
            ne: 0,
            se: 0,
        },
        WARN,
    );
    ui.add_space(12.0);
}

/// A pill group: an outlined container, segments with dividers, the chosen one
/// filled with the accent. Returns the index picked this frame.
pub fn pill_group(
    ui: &mut Ui,
    id: Id,
    options: &[&str],
    selected: usize,
    strong: bool,
    width: f32,
) -> Option<usize> {
    let height = 42.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(10),
        CARD,
        Stroke::new(1.0_f32, STROKE),
        StrokeKind::Inside,
    );
    let segment = rect.width() / options.len().max(1) as f32;
    let mut picked = None;
    let response = ui.interact(rect, id, Sense::click());
    for (index, option) in options.iter().enumerate() {
        let segment_rect = Rect::from_min_size(
            rect.min + Vec2::new(segment * index as f32, 0.0),
            Vec2::new(segment, height),
        );
        let is_selected = index == selected;
        let hovered = response.hover_pos().is_some_and(|pos| segment_rect.contains(pos));
        if is_selected {
            painter.rect_filled(
                segment_rect.shrink(2.0),
                CornerRadius::same(8),
                if strong { ACCENT } else { ACCENT.gamma_multiply(0.18) },
            );
        } else if hovered {
            painter.rect_filled(
                segment_rect.shrink(2.0),
                CornerRadius::same(8),
                Color32::from_rgb(0x20, 0x25, 0x27),
            );
        }
        if index > 0 {
            painter.line_segment(
                [
                    egui::pos2(segment_rect.left(), rect.top() + 6.0),
                    egui::pos2(segment_rect.left(), rect.bottom() - 6.0),
                ],
                Stroke::new(1.0_f32, STROKE),
            );
        }
        let colour = if is_selected {
            if strong { ON_ACCENT } else { ACCENT }
        } else {
            DIM
        };
        painter.text(
            segment_rect.center(),
            Align2::CENTER_CENTER,
            *option,
            FontId::proportional(13.0),
            colour,
        );
        if hovered && response.clicked() {
            picked = Some(index);
        }
    }
    picked
}

/// A toggle pill: 42x24, knob on the right when it is on.
pub fn switch(ui: &mut Ui, on: bool) -> bool {
    let size = Vec2::new(46.0, 26.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(12), if on { SWITCH_ON } else { TRACK });
    let knob_x = if on {
        rect.right() - 13.0
    } else {
        rect.left() + 13.0
    };
    painter.circle_filled(
        egui::pos2(knob_x, rect.center().y),
        10.0,
        if on { Color32::WHITE } else { FAINT },
    );
    response.clicked()
}

/// The one action a pane is about: the accent button, 44 high.
pub fn primary_button(ui: &mut Ui, label: &str, enabled: bool) -> bool {
    button(ui, label, ButtonKind::Primary, enabled)
}

pub fn ghost_button(ui: &mut Ui, label: &str) -> bool {
    button(ui, label, ButtonKind::Ghost, true)
}

pub fn ghost_button_enabled(ui: &mut Ui, label: &str, enabled: bool) -> bool {
    button(ui, label, ButtonKind::Ghost, enabled)
}

pub fn danger_button(ui: &mut Ui, label: &str) -> bool {
    button(ui, label, ButtonKind::Danger, true)
}

enum ButtonKind {
    Primary,
    Ghost,
    Danger,
}

fn button(ui: &mut Ui, label: &str, kind: ButtonKind, enabled: bool) -> bool {
    let text_width = label.chars().count() as f32 * 8.2 + 34.0;
    let size = Vec2::new(text_width.max(96.0), 44.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let painter = ui.painter();
    let hovered = enabled && response.hovered();
    let (fill, stroke, colour) = match kind {
        ButtonKind::Primary => (
            if hovered { ACCENT } else { ACCENT_DEEP },
            Stroke::new(1.0_f32, ACCENT),
            ON_ACCENT,
        ),
        ButtonKind::Ghost => (
            if hovered {
                Color32::from_rgb(0x20, 0x25, 0x27)
            } else {
                Color32::TRANSPARENT
            },
            Stroke::new(1.0_f32, STROKE),
            TEXT,
        ),
        ButtonKind::Danger => (
            Color32::TRANSPARENT,
            Stroke::new(1.0_f32, BAD.gamma_multiply(0.55)),
            BAD,
        ),
    };
    let (fill, colour) = if enabled {
        (fill, colour)
    } else {
        (Color32::TRANSPARENT, FAINT)
    };
    painter.rect(rect, CornerRadius::same(10), fill, stroke, StrokeKind::Inside);
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.5),
        colour,
    );
    response.clicked()
}

/// A text field with the raised fill and the mono face the app uses for values.
/// The frame is painted here rather than left to the widget, so the field looks
/// the same on every platform's default theme.
pub fn field(ui: &mut Ui, text: &mut String, hint: &str, width: f32) -> Response {
    let width = if width <= 0.0 { ui.available_width() } else { width };
    let height = 42.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let focused = ui.memory(|memory| memory.has_focus(Id::new(("field", rect.left() as i64, rect.top() as i64))));
    ui.painter().rect(
        rect,
        CornerRadius::same(10),
        RAISED,
        Stroke::new(1.0_f32, if focused { ACCENT } else { STROKE }),
        StrokeKind::Inside,
    );
    let inner = rect.shrink2(Vec2::new(11.0, 8.0));
    let mut child = ui.new_child(
        UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::left_to_right(Align::Center)),
    );
    let edit = egui::TextEdit::singleline(text)
        .font(FontId::monospace(13.5))
        .text_color(TEXT)
        .frame(false)
        .hint_text(
            egui::RichText::new(hint)
                .color(FAINT)
                .font(FontId::monospace(13.5)),
        )
        .desired_width(inner.width())
        .margin(egui::Margin::ZERO)
        .vertical_align(Align::Center);
    child.add_sized(inner.size(), edit)
}

/// A multi-line field, for the environment list.
pub fn text_area(ui: &mut Ui, text: &mut String, rows: usize) -> Response {
    let height = rows as f32 * 19.0 + 20.0;
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::same(10),
        RAISED,
        Stroke::new(1.0_f32, STROKE),
        StrokeKind::Inside,
    );
    let inner = rect.shrink2(Vec2::new(11.0, 9.0));
    let mut child = ui.new_child(
        UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::left_to_right(Align::Min)),
    );
    let edit = egui::TextEdit::multiline(text)
        .font(FontId::monospace(13.0))
        .text_color(TEXT)
        .frame(false)
        .desired_width(inner.width())
        .desired_rows(rows)
        .margin(egui::Margin::ZERO)
        .code_editor();
    child.add_sized(inner.size(), edit)
}

/// The status dot in the footer.
pub fn dot(ui: &mut Ui, colour: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
    ui.painter()
        .circle_filled(rect.center(), 4.0, colour);
}

/// A thin rule, for the end of a group of rows.
pub fn hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0_f32, HAIRLINE),
    );
}

/// A row of a setting list: label and description on the left, and whatever
/// control the caller draws on the right. `alternate` tints every second row,
/// which is what makes a long list readable. The control column is a fixed
/// width so a long description wraps instead of running under the control.
pub fn setting_row(
    ui: &mut Ui,
    alternate: bool,
    label: &str,
    description: &str,
    control: impl FnOnce(&mut Ui),
) {
    let width = ui.available_width();
    // A row is a label column and a control column: the label keeps `width -
    // CONTROL` and the description is measured against exactly that, so a
    // sentence that wraps pushes the row taller instead of into the control.
    const CONTROL: f32 = 478.0;
    let label_width = (width - CONTROL).max(160.0);
    let description_height = if description.is_empty() {
        0.0
    } else {
        ui.fonts(|fonts| {
            fonts
                .layout(
                    description.to_string(),
                    FontId::proportional(13.0),
                    DIM,
                    label_width,
                )
                .size()
                .y
        })
    };
    let height = if description.is_empty() {
        52.0
    } else {
        42.0 + description_height
    };
    let full = Rect::from_min_size(ui.cursor().min, Vec2::new(width, height));
    if alternate {
        ui.painter().rect_filled(
            full,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(0x19, 0x1D, 0x1F, 90),
        );
    }
    let mut child = ui.new_child(UiBuilder::new().max_rect(full));
    child.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(label_width, height),
            egui::Layout::top_down(Align::Min),
            |ui| {
                ui.add_space(12.0);
                ui.label(egui::RichText::new(label).size(15.0).strong().color(TEXT));
                if !description.is_empty() {
                    ui.add_space(3.0);
                    ui.label(
                        egui::RichText::new(description)
                            .size(13.0)
                            .color(DIM)
                            .line_height(Some(16.0)),
                    );
                }
            },
        );
        ui.allocate_ui_with_layout(
            Vec2::new(CONTROL, height),
            egui::Layout::right_to_left(Align::Center),
            |ui| control(ui),
        );
    });
    ui.painter().line_segment(
        [
            egui::pos2(full.left(), full.bottom()),
            egui::pos2(full.right(), full.bottom()),
        ],
        Stroke::new(1.0_f32, HAIRLINE),
    );
    ui.advance_cursor_after_rect(full);
}

/// The sidebar's item: an accent bar and a lighter fill for the active one.
pub fn nav_item(ui: &mut Ui, label: &str, active: bool) -> bool {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 42.0), Sense::click());
    if active {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(8), RAISED);
        ui.painter().rect_filled(
            Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height())),
            CornerRadius::same(2),
            ACCENT,
        );
    } else if response.hovered() {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(8),
            Color32::from_rgba_unmultiplied(0x19, 0x1D, 0x1F, 100),
        );
    }
    ui.painter().text(
        rect.left_center() + Vec2::new(16.0, 0.0),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(15.0),
        if active { TEXT } else { DIM },
    );
    response.clicked()
}

/// A monospaced block of log text inside a scroll area.
pub fn log_view(ui: &mut Ui, text: &str, height: f32) {
    egui::Frame::new()
        .fill(Color32::from_rgb(0x0B, 0x0D, 0x0E))
        .stroke(Stroke::new(1.0_f32, HAIRLINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical()
                .max_height(height)
                .auto_shrink([false, true])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(text)
                            .font(FontId::monospace(11.5))
                            .color(TEXT),
                    );
                });
        });
}

/// A small coloured tag, like `MISSING`.
pub fn tag(ui: &mut Ui, text: &str, colour: Color32) {
    let width = text.chars().count() as f32 * 6.6 + 16.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 20.0), Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::same(10),
        colour.gamma_multiply(0.16),
        Stroke::new(1.0_f32, colour.gamma_multiply(0.45)),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(10.5),
        colour,
    );
}
