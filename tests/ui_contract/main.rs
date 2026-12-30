//! Windowless interaction and scene construction contracts.
#![cfg(feature = "wgpu")]

mod layout;
mod scenes;
mod waves;

use std::time::Instant;

use sim_engine::{Color, DrawCommand, Rect, Scene, Vec2};
use winit::keyboard::KeyCode;

use layout::{InteractionTarget, UiLayout, normalized_track_amount};
use scenes::{build_edge_case_scene, build_fluid_scene, build_gas_scene, build_menu_scene};
use waves::{SimpleRandom, WAVE_SAMPLE_COUNT, WaveChallenge, build_wave_scene, wave_screen_points};

const WAVE_COUNT: usize = 4;
const WAVE_COLORS: [Color; WAVE_COUNT] = [
    Color::rgb(0.073, 0.651, 0.752),
    Color::rgb(0.930, 0.552, 0.063),
    Color::rgb(0.095, 0.604, 0.286),
    Color::rgb(0.965, 0.141, 0.117),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Screen {
    Menu,
    FluidSimulation,
    GasSimulation,
    WaveSimulation,
    EdgeCaseLab,
}

struct Playback {
    screen: Screen,
    playing: bool,
    animation_time: f32,
    previous_frame: Instant,
}

impl Playback {
    fn new() -> Self {
        Self {
            screen: Screen::Menu,
            playing: true,
            animation_time: 0.0,
            previous_frame: Instant::now(),
        }
    }

    fn hard_reset(&mut self) {
        self.playing = false;
        self.animation_time = 0.0;
    }

    fn show_simulation(&mut self, screen: Screen) {
        if screen == Screen::Menu {
            return;
        }
        self.screen = screen;
        self.previous_frame = Instant::now();
    }

    fn handle_key(&mut self, key_code: KeyCode) {
        match (self.screen, key_code) {
            (Screen::Menu, KeyCode::Digit1 | KeyCode::Enter | KeyCode::Space) => {
                self.show_simulation(Screen::FluidSimulation);
            }
            (Screen::Menu, KeyCode::Digit2) => {
                self.show_simulation(Screen::GasSimulation);
            }
            (Screen::Menu, KeyCode::Digit3) => {
                self.show_simulation(Screen::WaveSimulation);
            }
            (Screen::Menu, KeyCode::Digit4) => {
                self.show_simulation(Screen::EdgeCaseLab);
            }
            (screen, KeyCode::Escape) if screen != Screen::Menu => self.screen = Screen::Menu,
            (screen, KeyCode::Space) if screen != Screen::Menu => {
                self.playing = !self.playing;
            }
            (screen, KeyCode::KeyR) if screen != Screen::Menu => self.hard_reset(),
            _ => {}
        }
    }

    fn update_animation(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.previous_frame)
            .as_secs_f32()
            .min(0.05);
        self.previous_frame = now;
        if self.screen != Screen::Menu && self.playing {
            self.animation_time += elapsed;
        }
    }
}

#[test]
fn track_amount_clamps_to_interactive_range() {
    assert_eq!(normalized_track_amount(-20.0, 10.0, 110.0), 0.0);
    assert_eq!(normalized_track_amount(60.0, 10.0, 110.0), 0.5);
    assert_eq!(normalized_track_amount(160.0, 10.0, 110.0), 1.0);
}

#[test]
fn menu_buttons_have_distinct_navigation_targets() {
    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let expected = [
        Screen::FluidSimulation,
        Screen::GasSimulation,
        Screen::WaveSimulation,
        Screen::EdgeCaseLab,
    ];

    for ((screen, button), expected_screen) in layout.menu_buttons().into_iter().zip(expected) {
        assert_eq!(screen, expected_screen);
        assert_eq!(
            layout.menu_hit_test(button.center()),
            Some(InteractionTarget::MenuSimulation(expected_screen))
        );
    }
    assert!(build_menu_scene(layout).command_count() > 20);
}

#[test]
fn keyboard_navigation_enters_simulation_and_escape_returns_to_menu() {
    let mut application = Playback::new();
    assert_eq!(application.screen, Screen::Menu);

    application.handle_key(KeyCode::Escape);
    assert_eq!(application.screen, Screen::Menu);

    application.handle_key(KeyCode::Enter);
    assert_eq!(application.screen, Screen::FluidSimulation);

    application.animation_time = 3.5;
    application.handle_key(KeyCode::Space);
    assert!(!application.playing);
    application.handle_key(KeyCode::KeyR);
    assert_eq!(application.animation_time, 0.0);

    application.handle_key(KeyCode::Escape);
    assert_eq!(application.screen, Screen::Menu);

    application.handle_key(KeyCode::Digit4);
    assert_eq!(application.screen, Screen::EdgeCaseLab);
    application.handle_key(KeyCode::Escape);
    application.handle_key(KeyCode::Digit3);
    assert_eq!(application.screen, Screen::WaveSimulation);
}

#[test]
fn showcase_scenes_exercise_dense_clip_and_extreme_geometry_paths() {
    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let fluid = build_fluid_scene(layout, 1.25);
    let gas = build_gas_scene(layout, 1.25);
    let edge = build_edge_case_scene(layout);

    assert!(fluid.command_count() > 80);
    assert!(gas.command_count() > 180);
    assert!(
        gas.commands()
            .iter()
            .filter_map(|command| command.screen_clip())
            .count()
            >= 180
    );
    assert!(edge.commands().iter().any(|command| {
        if let DrawCommand::Line(line) = command.command() {
            ((line.to() - line.from()).length() - 0.005).abs() < 0.000_001
        } else {
            false
        }
    }));
}

#[test]
fn four_frequency_sliders_have_distinct_hit_targets() {
    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let amounts = [0.2, 0.4, 0.6, 0.8];

    for (index, amount) in amounts.into_iter().enumerate() {
        assert_eq!(
            layout.hit_test(layout.frequency_knob(index, amount), &amounts, 0.5),
            Some(InteractionTarget::FrequencySlider(index))
        );
    }
    assert_eq!(
        layout.hit_test(layout.reset_button.center(), &amounts, 0.5),
        Some(InteractionTarget::ResetButton)
    );
    for (index, button) in layout.speed_selector_buttons.iter().enumerate() {
        assert_eq!(
            layout.hit_test(button.center(), &amounts, 0.5),
            Some(InteractionTarget::SpeedSelector(index))
        );
    }
}

#[test]
fn exact_match_is_successful_but_display_is_capped_below_one_hundred() {
    let challenge = WaveChallenge::exact_test_challenge();

    assert!(challenge.is_solved());
    assert_eq!(challenge.displayed_accuracy(), 99);
}

#[test]
fn randomized_challenge_can_snap_every_speed_and_frequency_to_target() {
    let mut random = SimpleRandom { state: 17 };
    let mut challenge = WaveChallenge::random(&mut random);
    challenge.snap_to_target();

    assert!(challenge.is_solved());
    assert_eq!(challenge.displayed_accuracy(), 99);
}

#[test]
fn changing_frequency_changes_only_the_selected_wave_geometry() {
    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let challenge = WaveChallenge::exact_test_challenge();
    let original = build_wave_scene(layout, &challenge, 0.0);
    let mut changed = challenge.clone();
    changed.frequency_amounts[2] = 0.9;
    let changed_scene = build_wave_scene(layout, &changed, 0.0);
    let original_waves = actual_wave_points(&original);
    let changed_waves = actual_wave_points(&changed_scene);

    assert_eq!(original_waves.len(), WAVE_COUNT);
    assert_eq!(changed_waves.len(), WAVE_COUNT);
    assert_eq!(original_waves[0], changed_waves[0]);
    assert_eq!(original_waves[1], changed_waves[1]);
    assert_ne!(original_waves[2], changed_waves[2]);
    assert_eq!(original_waves[3], changed_waves[3]);
}

#[test]
fn changing_speed_changes_only_the_selected_wave_geometry() {
    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let challenge = WaveChallenge::exact_test_challenge();
    let original = build_wave_scene(layout, &challenge, 0.8);
    let mut changed = challenge.clone();
    changed.speed_amounts[1] = 0.05;
    let changed_scene = build_wave_scene(layout, &changed, 0.8);
    let original_waves = actual_wave_points(&original);
    let changed_waves = actual_wave_points(&changed_scene);

    assert_eq!(original_waves.len(), WAVE_COUNT);
    assert_eq!(changed_waves.len(), WAVE_COUNT);
    assert_eq!(original_waves[0], changed_waves[0]);
    assert_ne!(original_waves[1], changed_waves[1]);
    assert_eq!(original_waves[2], changed_waves[2]);
    assert_eq!(original_waves[3], changed_waves[3]);
}

#[test]
fn target_and_actual_share_pause_and_hard_reset_timing() {
    let plot = Rect::from_min_size(Vec2::ZERO, Vec2::new(400.0, 120.0));
    let target_at_start = wave_screen_points(plot, 2.0, 1.4, 0.3, 0.0);
    let target_later = wave_screen_points(plot, 2.0, 1.4, 0.3, 0.7);
    assert_ne!(target_at_start, target_later);

    let layout = UiLayout::new(Vec2::new(1100.0, 760.0));
    let challenge = WaveChallenge::exact_test_challenge();
    let scene_at = |time| build_wave_scene(layout, &challenge, time);
    let initial = scene_at(0.0);
    let mut application = Playback::new();
    application.handle_key(KeyCode::Digit3);
    application.animation_time = 3.75;
    let paused = scene_at(application.animation_time);
    assert_ne!(target_dashes(&initial), target_dashes(&paused));
    assert_ne!(actual_wave_points(&initial), actual_wave_points(&paused));
    application.playing = false;
    application.previous_frame = Instant::now();
    application.update_animation(application.previous_frame + std::time::Duration::from_secs(1));
    assert_eq!(application.animation_time, 3.75);
    let still_paused = scene_at(application.animation_time);
    assert_eq!(target_dashes(&paused), target_dashes(&still_paused));
    assert_eq!(
        actual_wave_points(&paused),
        actual_wave_points(&still_paused)
    );

    application.hard_reset();

    assert_eq!(application.animation_time, 0.0);
    assert!(!application.playing);
    assert_eq!(
        wave_screen_points(plot, 2.0, 1.4, 0.3, application.animation_time),
        target_at_start
    );
    let reset = scene_at(application.animation_time);
    assert_eq!(target_dashes(&initial), target_dashes(&reset));
    assert_eq!(actual_wave_points(&initial), actual_wave_points(&reset));
}

fn target_dashes(scene: &Scene) -> Vec<(Vec2, Vec2)> {
    scene
        .commands()
        .iter()
        .filter_map(|command| match command.command() {
            DrawCommand::Line(line) => Some((line.from(), line.to())),
            _ => None,
        })
        .collect()
}

fn actual_wave_points(scene: &Scene) -> Vec<&[Vec2]> {
    scene
        .commands()
        .iter()
        .filter_map(|command| {
            if let DrawCommand::Polyline(polyline) = command.command()
                && polyline.points().len() == WAVE_SAMPLE_COUNT
            {
                return Some(polyline.points());
            }
            None
        })
        .collect()
}
