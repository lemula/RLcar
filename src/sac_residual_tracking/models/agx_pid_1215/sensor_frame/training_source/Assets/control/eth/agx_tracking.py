"""ETH v2 student observation and reward for the AGX TCM/SAC controller."""

from .carsim import PathProjection
from .protocol import ObservationHistory, RewardWeights, measurement_frame, reward_terms, tracking_outcome


class EthV2Tracking:
    def __init__(self, path, state, reference_speed_mps):
        self.projection = PathProjection(path)
        self.path_length = float(path['s'][-1])
        self.reference_speed_mps = reference_speed_mps
        self.history = ObservationHistory()
        self.weights = RewardWeights()
        self.error = None
        self.measure(state, 0.)

    def measure(self, state, sent_deg):
        ey, heading, _ = self.projection.measure(state)
        self.true_frame = measurement_frame(
            ey, heading, self.projection.preview(state.vx), self.error, sent_deg,
            beta=state.beta, yaw_rate=state.yaw_rate, speed_mps=state.vx,
            wheel_feedback_deg=state.steering_cmd_deg,
        )
        self.error = ey, heading
        self.sent_deg = sent_deg

    def advance(self, state, sent_deg):
        station_before = self.projection.station
        ey_before, _ = self.error
        delta = sent_deg - self.sent_deg
        self.measure(state, sent_deg)
        ey, heading = self.error
        station = self.projection.station
        completed, failed = tracking_outcome(ey, heading, station, self.path_length)
        terms = reward_terms(self.weights, ey_before, ey, heading, float(self.true_frame[1]),
                             float(self.true_frame[3]), delta, station-station_before,
                             self.reference_speed_mps, success=completed, failure=failed)
        signals = {
            'sent_steering_deg': sent_deg, 'sent_steering_delta_deg': delta,
            'heading_error_rad': heading,
            'lateral_error_rate_mps': float(self.true_frame[1]),
            'heading_error_rate_radps': float(self.true_frame[3]),
        }
        return completed, failed, {f'reward_{name}': value for name, value in terms.items()}, signals

    def observation(self, sensor_delay):
        # SAC stores a vector, and its TCM backbone reshapes it to [batch, 16, 14].
        return self.history.push_student(self.true_frame, sensor_delay).reshape(-1)
