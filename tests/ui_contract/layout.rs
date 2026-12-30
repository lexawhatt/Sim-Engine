use sim_engine::{Rect, Vec2};

use super::{Screen, WAVE_COUNT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InteractionTarget {
    MenuSimulation(Screen),
    PlaybackButton,
    ResetButton,
    FrequencySlider(usize),
    SpeedSelector(usize),
    SpeedSlider,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PaneLayout {
    pub(super) plot: Rect,
    slider_start: Vec2,
    slider_end: Vec2,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct UiLayout {
    pub(super) surface_size: Vec2,
    pub(super) panes: [PaneLayout; WAVE_COUNT],
    playback_button: Rect,
    pub(super) reset_button: Rect,
    pub(super) speed_selector_buttons: [Rect; WAVE_COUNT],
    speed_start: Vec2,
    speed_end: Vec2,
}

impl UiLayout {
    pub(super) fn new(surface_size: Vec2) -> Self {
        let margin = (surface_size.x().min(surface_size.y()) * 0.045).clamp(24.0, 38.0);
        let gap = 16.0;
        let bottom_height = 104.0;
        let grid_bottom = surface_size.y() - bottom_height - margin;
        let pane_width = (surface_size.x() - margin * 2.0 - gap) * 0.5;
        let pane_height = (grid_bottom - margin - gap) * 0.5;
        let panes = std::array::from_fn(|index| {
            let column = index % 2;
            let row = index / 2;
            let frame_min = Vec2::new(
                margin + column as f32 * (pane_width + gap),
                margin + row as f32 * (pane_height + gap),
            );
            let frame = Rect::from_min_size(frame_min, Vec2::new(pane_width, pane_height));
            let plot = Rect::new(
                frame.min() + Vec2::splat(12.0),
                Vec2::new(frame.max().x() - 12.0, frame.max().y() - 48.0),
            );
            let slider_y = frame.max().y() - 23.0;
            PaneLayout {
                plot,
                slider_start: Vec2::new(frame.min().x() + 18.0, slider_y),
                slider_end: Vec2::new(frame.max().x() - 18.0, slider_y),
            }
        });
        let controls_y = grid_bottom + (surface_size.y() - margin - grid_bottom) * 0.5;
        let button_size = 54.0;
        let playback_button = Rect::from_center_size(
            Vec2::new(margin + button_size * 0.5, controls_y),
            Vec2::splat(button_size),
        );
        let reset_button = Rect::from_center_size(
            Vec2::new(
                playback_button.max().x() + 12.0 + button_size * 0.5,
                controls_y,
            ),
            Vec2::splat(button_size),
        );
        let selector_size = 32.0;
        let selector_gap = 7.0;
        let selector_start_x = reset_button.max().x() + 18.0;
        let speed_selector_buttons = std::array::from_fn(|index| {
            Rect::from_min_size(
                Vec2::new(
                    selector_start_x + index as f32 * (selector_size + selector_gap),
                    controls_y - selector_size * 0.5,
                ),
                Vec2::splat(selector_size),
            )
        });
        let speed_start = Vec2::new(speed_selector_buttons[3].max().x() + 18.0, controls_y);
        let speed_end = Vec2::new(surface_size.x() * 0.57, controls_y);

        Self {
            surface_size,
            panes,
            playback_button,
            reset_button,
            speed_selector_buttons,
            speed_start,
            speed_end,
        }
    }

    pub(super) fn frequency_knob(self, index: usize, amount: f32) -> Vec2 {
        let pane = self.panes[index];
        pane.slider_start
            .lerp(pane.slider_end, amount.clamp(0.0, 1.0))
    }

    fn speed_knob(self, amount: f32) -> Vec2 {
        self.speed_start
            .lerp(self.speed_end, amount.clamp(0.0, 1.0))
    }

    fn menu_panel(self) -> Rect {
        Rect::from_center_size(
            self.surface_size * 0.5,
            Vec2::new(
                (self.surface_size.x() - 64.0).min(720.0),
                (self.surface_size.y() - 64.0).min(600.0),
            ),
        )
    }

    pub(super) fn menu_buttons(self) -> [(Screen, Rect); 4] {
        let panel = self.menu_panel();
        let gap = 16.0;
        let button_width = (panel.width() - 96.0 - gap) * 0.5;
        let button_height = 72.0;
        let first_center = Vec2::new(
            panel.center().x() - (button_width + gap) * 0.5,
            panel.max().y() - 188.0,
        );
        let screens = [
            Screen::FluidSimulation,
            Screen::GasSimulation,
            Screen::WaveSimulation,
            Screen::EdgeCaseLab,
        ];
        std::array::from_fn(|index| {
            let column = index % 2;
            let row = index / 2;
            (
                screens[index],
                Rect::from_center_size(
                    first_center
                        + Vec2::new(
                            column as f32 * (button_width + gap),
                            row as f32 * (button_height + gap),
                        ),
                    Vec2::new(button_width, button_height),
                ),
            )
        })
    }

    pub(super) fn menu_hit_test(self, logical_point: Vec2) -> Option<InteractionTarget> {
        for (screen, button) in self.menu_buttons() {
            if rect_contains(button, logical_point) {
                return Some(InteractionTarget::MenuSimulation(screen));
            }
        }
        None
    }

    pub(super) fn hit_test(
        self,
        logical_point: Vec2,
        frequency_amounts: &[f32; WAVE_COUNT],
        speed_amount: f32,
    ) -> Option<InteractionTarget> {
        if rect_contains(self.playback_button, logical_point) {
            return Some(InteractionTarget::PlaybackButton);
        }
        if rect_contains(self.reset_button, logical_point) {
            return Some(InteractionTarget::ResetButton);
        }
        for (index, selector) in self.speed_selector_buttons.iter().enumerate() {
            if rect_contains(*selector, logical_point) {
                return Some(InteractionTarget::SpeedSelector(index));
            }
        }
        for (index, pane) in self.panes.iter().enumerate() {
            if (logical_point - self.frequency_knob(index, frequency_amounts[index]))
                .length_squared()
                <= 17.0 * 17.0
                || track_contains(pane.slider_start, pane.slider_end, logical_point)
            {
                return Some(InteractionTarget::FrequencySlider(index));
            }
        }
        if (logical_point - self.speed_knob(speed_amount)).length_squared() <= 18.0 * 18.0
            || track_contains(self.speed_start, self.speed_end, logical_point)
        {
            return Some(InteractionTarget::SpeedSlider);
        }
        None
    }

    pub(super) fn screen_to_world(self, logical: Vec2) -> Vec2 {
        Vec2::new(
            logical.x() - self.surface_size.x() * 0.5,
            self.surface_size.y() * 0.5 - logical.y(),
        )
    }

    pub(super) fn screen_rect_to_world(self, logical: Rect) -> Rect {
        Rect::new(
            self.screen_to_world(logical.max()),
            self.screen_to_world(logical.min()),
        )
        .normalized()
    }
}

pub(super) fn normalized_track_amount(value: f32, start: f32, end: f32) -> f32 {
    ((value - start) / (end - start)).clamp(0.0, 1.0)
}

fn track_contains(start: Vec2, end: Vec2, point: Vec2) -> bool {
    rect_contains(
        Rect::new(start - Vec2::new(10.0, 14.0), end + Vec2::new(10.0, 14.0)),
        point,
    )
}

fn rect_contains(rect: Rect, point: Vec2) -> bool {
    let rect = rect.normalized();
    point.x() >= rect.min().x()
        && point.x() <= rect.max().x()
        && point.y() >= rect.min().y()
        && point.y() <= rect.max().y()
}
