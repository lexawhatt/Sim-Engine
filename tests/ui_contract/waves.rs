use sim_engine::{Color, Rect, Scene, Vec2};

use super::{UiLayout, WAVE_COLORS, WAVE_COUNT};

pub(super) const WAVE_SAMPLE_COUNT: usize = 48;
const TARGET_DASH_COUNT: usize = 8;
const MIN_FREQUENCY: f32 = 0.65;
const MAX_FREQUENCY: f32 = 5.25;
const MIN_SPEED: f32 = 0.0;
const MAX_SPEED: f32 = 2.4;
const SUCCESS_ACCURACY: f32 = 0.93;

#[derive(Debug, Clone)]
pub(super) struct WaveChallenge {
    target_frequencies: [f32; WAVE_COUNT],
    target_speeds: [f32; WAVE_COUNT],
    pub(super) frequency_amounts: [f32; WAVE_COUNT],
    pub(super) speed_amounts: [f32; WAVE_COUNT],
    amplitude_amounts: [f32; WAVE_COUNT],
}

impl WaveChallenge {
    pub(super) fn random(random: &mut SimpleRandom) -> Self {
        let target_frequencies = [
            random.range(0.75, 1.35),
            random.range(4.05, 5.0),
            random.range(1.65, 2.65),
            random.range(2.75, 3.85),
        ];
        let amplitude_amounts = [
            random.range(0.17, 0.24),
            random.range(0.27, 0.34),
            random.range(0.36, 0.44),
            random.range(0.20, 0.29),
        ];
        let target_speeds = [
            random.range(0.35, 0.72),
            random.range(1.78, 2.28),
            random.range(0.82, 1.18),
            random.range(1.30, 1.68),
        ];
        let mut frequency_amounts = target_frequencies.map(frequency_to_amount);
        for amount in &mut frequency_amounts {
            let offset =
                random.range(0.13, 0.31) * if random.next_unit() < 0.5 { -1.0 } else { 1.0 };
            *amount = (*amount + offset).clamp(0.0, 1.0);
        }
        let mut speed_amounts = target_speeds.map(speed_to_amount);
        for amount in &mut speed_amounts {
            let offset =
                random.range(0.14, 0.30) * if random.next_unit() < 0.5 { -1.0 } else { 1.0 };
            *amount = (*amount + offset).clamp(0.0, 1.0);
        }
        Self {
            target_frequencies,
            target_speeds,
            frequency_amounts,
            speed_amounts,
            amplitude_amounts,
        }
    }

    fn frequency(&self, index: usize) -> f32 {
        amount_to_frequency(self.frequency_amounts[index])
    }

    fn speed(&self, index: usize) -> f32 {
        amount_to_speed(self.speed_amounts[index])
    }

    fn raw_accuracy(&self) -> f32 {
        let frequency_error = self
            .target_frequencies
            .iter()
            .enumerate()
            .map(|(index, target)| {
                (self.frequency(index) - target).abs() / (MAX_FREQUENCY - MIN_FREQUENCY)
            })
            .sum::<f32>()
            / WAVE_COUNT as f32;
        let speed_error = self
            .target_speeds
            .iter()
            .enumerate()
            .map(|(index, target)| (self.speed(index) - target).abs() / (MAX_SPEED - MIN_SPEED))
            .sum::<f32>()
            / WAVE_COUNT as f32;
        (1.0 - (frequency_error * 0.62 + speed_error * 0.38) * 3.2).clamp(0.0, 1.0)
    }

    pub(super) fn displayed_accuracy(&self) -> u32 {
        (self.raw_accuracy() * 99.0).round().clamp(0.0, 99.0) as u32
    }

    pub(super) fn is_solved(&self) -> bool {
        self.raw_accuracy() >= SUCCESS_ACCURACY
            && self
                .target_frequencies
                .iter()
                .enumerate()
                .all(|(index, target)| (self.frequency(index) - target).abs() <= 0.16)
            && self
                .target_speeds
                .iter()
                .enumerate()
                .all(|(index, target)| (self.speed(index) - target).abs() <= 0.10)
    }

    pub(super) fn snap_to_target(&mut self) {
        self.frequency_amounts = self.target_frequencies.map(frequency_to_amount);
        self.speed_amounts = self.target_speeds.map(speed_to_amount);
    }

    pub(super) fn exact_test_challenge() -> Self {
        let target_frequencies = [1.0, 4.5, 2.2, 3.2];
        let target_speeds = [0.5, 2.0, 1.0, 1.5];
        Self {
            target_frequencies,
            target_speeds,
            frequency_amounts: target_frequencies.map(frequency_to_amount),
            speed_amounts: target_speeds.map(speed_to_amount),
            amplitude_amounts: [0.2, 0.3, 0.4, 0.25],
        }
    }
}

fn amount_to_frequency(amount: f32) -> f32 {
    MIN_FREQUENCY + (MAX_FREQUENCY - MIN_FREQUENCY) * amount.clamp(0.0, 1.0)
}

fn frequency_to_amount(frequency: f32) -> f32 {
    ((frequency - MIN_FREQUENCY) / (MAX_FREQUENCY - MIN_FREQUENCY)).clamp(0.0, 1.0)
}

fn amount_to_speed(amount: f32) -> f32 {
    MIN_SPEED + (MAX_SPEED - MIN_SPEED) * amount.clamp(0.0, 1.0)
}

fn speed_to_amount(speed: f32) -> f32 {
    ((speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)).clamp(0.0, 1.0)
}

pub(super) struct SimpleRandom {
    pub(super) state: u64,
}

impl SimpleRandom {
    fn next_unit(&mut self) -> f32 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        (value as u32) as f32 / u32::MAX as f32
    }

    fn range(&mut self, minimum: f32, maximum: f32) -> f32 {
        minimum + (maximum - minimum) * self.next_unit()
    }
}

pub(super) fn build_wave_scene(
    layout: UiLayout,
    challenge: &WaveChallenge,
    animation_time: f32,
) -> Scene {
    let background = Color::rgb8(16, 18, 22);
    let target_color = Color::rgba8(218, 224, 229, 126);
    let mut scene = Scene::new(background).expect("background is finite");

    for (index, pane) in layout.panes.iter().copied().enumerate() {
        for dash_index in 0..TARGET_DASH_COUNT {
            let start_amount = dash_index as f32 / TARGET_DASH_COUNT as f32;
            let end_amount = (dash_index as f32 + 0.58) / TARGET_DASH_COUNT as f32;
            let start = wave_screen_point(
                pane.plot,
                challenge.target_frequencies[index],
                challenge.target_speeds[index],
                challenge.amplitude_amounts[index],
                animation_time,
                start_amount,
            );
            let end = wave_screen_point(
                pane.plot,
                challenge.target_frequencies[index],
                challenge.target_speeds[index],
                challenge.amplitude_amounts[index],
                animation_time,
                end_amount,
            );
            scene.line(
                layout.screen_to_world(start),
                layout.screen_to_world(end),
                1.7,
                target_color,
            );
        }

        let actual = wave_screen_points(
            pane.plot,
            challenge.frequency(index),
            challenge.speed(index),
            challenge.amplitude_amounts[index],
            animation_time,
        )
        .into_iter()
        .map(|point| layout.screen_to_world(point))
        .collect();
        scene.polyline(actual, 3.0, WAVE_COLORS[index].with_alpha(0.94));
    }
    scene
}

pub(super) fn wave_screen_points(
    plot: Rect,
    frequency: f32,
    speed: f32,
    amplitude_amount: f32,
    animation_time: f32,
) -> Vec<Vec2> {
    let mut points = Vec::with_capacity(WAVE_SAMPLE_COUNT);
    for sample in 0..WAVE_SAMPLE_COUNT {
        let amount = sample as f32 / (WAVE_SAMPLE_COUNT - 1) as f32;
        points.push(wave_screen_point(
            plot,
            frequency,
            speed,
            amplitude_amount,
            animation_time,
            amount,
        ));
    }
    points
}

fn wave_screen_point(
    plot: Rect,
    frequency: f32,
    speed: f32,
    amplitude_amount: f32,
    animation_time: f32,
    amount: f32,
) -> Vec2 {
    let horizontal_padding = 10.0;
    let wave_width = plot.width() - horizontal_padding * 2.0;
    let amplitude = plot.height() * amplitude_amount;
    let x = plot.min().x() + horizontal_padding + wave_width * amount;
    let envelope = (amount * std::f32::consts::PI).sin().max(0.0).powf(0.18);
    let y = plot.center().y()
        + (amount * std::f32::consts::TAU * frequency + animation_time * speed).sin()
            * amplitude
            * envelope;
    Vec2::new(x, y)
}
