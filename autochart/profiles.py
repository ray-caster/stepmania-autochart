from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    min_gap: int
    median_nps: float
    nps_band: tuple[float, float]
    jump_rate: float
    hold_rate: float
    jack_rate: float
    meter_fit: tuple[float, float]
    meter_range: tuple[int, int]

    def meter(self, notes_per_second: float) -> int:
        slope, intercept = self.meter_fit
        minimum, maximum = self.meter_range
        return max(minimum, min(maximum, round(slope * notes_per_second + intercept)))


MAX_REPEAT_RATE = 0.20
PROFILES = {
    "Beginner": Profile(2, 0.81, (0.44, 1.41), 0.028, 0.12, 0.10, (1.18, 0.66), (1, 3)),
    "Easy": Profile(2, 1.68, (1.04, 2.39), 0.056, 0.09, 0.10, (1.26, 1.38), (2, 5)),
    "Medium": Profile(1, 2.56, (1.79, 3.57), 0.085, 0.09, 0.08, (1.17, 2.96), (4, 8)),
    "Hard": Profile(1, 3.67, (2.45, 5.62), 0.135, 0.08, 0.06, (0.92, 4.87), (6, 11)),
    "Challenge": Profile(1, 4.97, (3.55, 7.28), 0.20, 0.07, 0.05, (0.85, 5.97), (8, 14)),
}
FIVE = tuple(PROFILES)
