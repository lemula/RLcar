import ctypes
import math
import os
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .common import VehicleState
from .vs_solver import vs_solver


@dataclass
class SteeringFeedbackState(VehicleState):
    steering_feedback_deg: float


class CarSimBackend:
    def __init__(
        self,
        sim_file_path: str,
        controller_sample_time: float,
        target_speed: float,
        requested_t_stop: Optional[float] = None,
        *,
        show_error_dialog: bool = True,
        read_initial_state: bool = False,
        steering_feedback: bool = False,
    ) -> None:
        self.sim_file_path = sim_file_path
        self.solver = vs_solver()
        if requested_t_stop is not None:
            self._ensure_solver_t_stop(sim_file_path, requested_t_stop)
        self.dll_path, self.dll_handle = self._resolve_compatible_dll(sim_file_path)
        if not self.solver.get_api(self.dll_handle):
            raise RuntimeError("Failed to load required CarSim solver API")
        if not show_error_dialog:
            self.dll_handle.vs_set_opt_error_dialog(0)

        self.config = self.solver.read_configuration(sim_file_path)
        self.plant_dt = self.config["t_step"]
        if self.plant_dt <= 0 or self.config["t_stop"] <= self.config["t_start"]:
            detail = self.solver.error_message() or str(self.config)
            raise RuntimeError(f"CarSim configuration failed: {detail}")
        self.steering_feedback = steering_feedback
        expected_exports = 9 if steering_feedback else 7
        if (self.config["n_import"], self.config["n_export"]) != (3, expected_exports):
            raise RuntimeError(f"CarSim requires 3 inputs and {expected_exports} outputs: {self.config}")
        self.control_steps = max(1, int(round(controller_sample_time / self.plant_dt)))
        self.t_current = self.config["t_start"]
        self.t_stop = self.config["t_stop"]
        self.export_vars = (self.solver.copy_export_vars(self.config["n_export"]) if read_initial_state or steering_feedback
                            else [0.0] * self.config["n_export"])
        self.import_vars = [0.0, 0.0, target_speed]
        self.last_steer_cmd_deg = 0.0

    @classmethod
    def _resolve_input_par_path(cls, sim_file_path: str) -> Optional[str]:
        macros = {}
        with open(sim_file_path, "r", encoding="utf-8") as sim_file:
            for line in sim_file:
                stripped = line.lstrip()
                if stripped.startswith("SET_MACRO "):
                    parts = stripped.split(maxsplit=2)
                    if len(parts) == 3:
                        macros[parts[1]] = parts[2].strip()
                    continue
                if stripped.startswith("INPUT "):
                    raw_path = stripped.split(maxsplit=1)[1].strip()
                    return cls._expand_macros(raw_path, macros)
        return None

    @staticmethod
    def _expand_macros(text: str, macros: dict[str, str]) -> str:
        expanded = text
        for _ in range(10):
            updated = expanded
            for key, value in macros.items():
                updated = updated.replace(key, value)
            if updated == expanded:
                break
            expanded = updated
        expanded = re.sub(r"\$\([^)]*\)\$", "", expanded)
        return os.path.normpath(expanded)

    def _ensure_solver_t_stop(self, sim_file_path: str, requested_t_stop: float) -> None:
        input_par_path = self._resolve_input_par_path(sim_file_path)
        if input_par_path is None or not os.path.exists(input_par_path):
            return

        with open(input_par_path, "r", encoding="utf-8") as fp:
            lines = fp.readlines()

        updated = False
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith("TSTOP "):
                parts = stripped.split()
                if len(parts) >= 2:
                    current_t_stop = float(parts[1])
                    if abs(requested_t_stop - current_t_stop) > 1e-9:
                        indent = line[: len(line) - len(line.lstrip())]
                        trailing_comment = ""
                        if "!" in line:
                            trailing_comment = " !" + line.split("!", maxsplit=1)[1].rstrip("\n")
                        lines[idx] = f"{indent}TSTOP {requested_t_stop:.6f}{trailing_comment}\n"
                        updated = True
                break

        if updated:
            with open(input_par_path, "w", encoding="utf-8") as fp:
                fp.writelines(lines)
            print(f"updated solver stop time in {input_par_path} to {requested_t_stop:.2f}s")

    def _resolve_compatible_dll(self, sim_file_path: str):
        dll_path = self.solver.get_dll_path(sim_file_path)
        if os.path.exists(dll_path):
            try:
                return dll_path, ctypes.CDLL(dll_path)
            except OSError as exc:
                if exc.winerror != 193:
                    raise

        solver_dir = os.path.dirname(dll_path)
        bitness = struct.calcsize("P") * 8
        fallback_path = os.path.join(solver_dir, f"carsim_{bitness}.dll")
        if not os.path.exists(fallback_path):
            raise FileNotFoundError(f"Cannot find a compatible solver DLL: {fallback_path}")
        return fallback_path, ctypes.CDLL(fallback_path)

    def set_control(self, steer_cmd_deg: float, target_speed: float) -> None:
        self.last_steer_cmd_deg = float(steer_cmd_deg)
        self.import_vars = [self.last_steer_cmd_deg, self.last_steer_cmd_deg, float(target_speed)]

    def step_control_interval(self) -> None:
        for _ in range(self.control_steps):
            if self.t_current + 0.5 * self.plant_dt >= self.t_stop:
                break
            return_code, self.export_vars = self.solver.integrate_io(self.t_current, self.import_vars, self.export_vars)
            if return_code != 0:
                self.solver.print_error()
                raise RuntimeError(f"Solver returned error code {return_code} at t={self.t_current:.4f}")
            self.t_current += self.plant_dt

    def state(self) -> VehicleState:
        extra = {}
        state_type = VehicleState
        if self.steering_feedback:
            angle = (self.export_vars[7] + self.export_vars[8]) / 2
            if not math.isfinite(angle):
                raise FloatingPointError("Nonfinite front-wheel steering feedback")
            state_type = SteeringFeedbackState
            extra["steering_feedback_deg"] = angle
        return state_type(
            x=float(self.export_vars[0]),
            y=float(self.export_vars[1]),
            yaw=math.radians(float(self.export_vars[3])),
            vx=float(self.export_vars[5]),
            vy=float(self.export_vars[6]),
            yaw_rate=math.radians(float(self.export_vars[4])),
            beta=math.radians(float(self.export_vars[2])),
            steering_cmd_deg=self.last_steer_cmd_deg,
            **extra,
        )

    def terminate(self) -> None:
        self.solver.terminate_run(self.t_current)


def prepare_carsim_run(sim_file: Path, run_dir: Path, *,
                       target_speed: Optional[float] = None, stop_time: Optional[float] = None,
                       steering_feedback: bool = False) -> Path:
    """Copy the input PAR and redirect standard solver outputs into this run."""
    sim_file = sim_file.resolve(strict=True)
    run_dir = run_dir.resolve()
    source_par_value = CarSimBackend._resolve_input_par_path(str(sim_file))
    if source_par_value is None:
        raise ValueError(f"Missing INPUT in {sim_file}")
    source_par = sim_file.parent / source_par_value
    text = sim_file.read_text(encoding="utf-8")
    par_text = source_par.read_text(encoding="utf-8")
    ports = re.findall(r"(?im)^\s*(IMPORT|EXPORT)[ \t]+(\w+)", par_text)
    expected = [("IMPORT", name) for name in ("IMP_STEER_L1", "IMP_STEER_R1", "IMP_SPEED")]
    expected += [("EXPORT", name) for name in ("XO", "YO", "BETA", "YAW", "AVZ", "VX", "VY")]
    if [(role.upper(), name.upper()) for role, name in ports] != expected:
        raise ValueError(f"Unexpected CarSim input/output order in {source_par}")
    overrides = []
    if steering_feedback:
        overrides.append((r"(?im)^EXPORT Vy[ \t]*$", "EXPORT Vy\nEXPORT Steer_L1\nEXPORT Steer_R1"))
        text, count = re.subn(r"(?m)^PORTS_EXP\s+1,7[ \t]*$", "PORTS_EXP 1,9", text)
        if count != 1:
            raise ValueError(f"Expected one seven-output CarSim port group in {sim_file}")
    if target_speed is not None:
        overrides.extend((
            (r"(?m)^SPEED_TARGET_CONSTANT [^\n]*", f"SPEED_TARGET_CONSTANT {target_speed}"),
            (r"(?m)^IMPORT IMP_SPEED Replace [^ \n]+", f"IMPORT IMP_SPEED Replace {target_speed}"),
        ))
    if stop_time is not None:
        overrides.append((r"(?m)^TSTOP [^\n]*", f"TSTOP {stop_time:.6f}"))
    for pattern, replacement in overrides:
        par_text, count = re.subn(pattern, replacement, par_text)
        if count != 1:
            raise ValueError(f"Expected one CarSim setting matching {pattern} in {source_par}")
    paths = {"INPUT": "input.par", "FILEBASE": "LastRun", "INPUTARCHIVE": "LastRun_all.par",
             "ECHO": "LastRun_echo.par", "FINAL": "LastRun_end.par", "LOGFILE": "LastRun_log.txt",
             "ERDFILE": "LastRun.vs"}
    for keyword, filename in paths.items():
        text, count = re.subn(rf"(?m)^[ \t]*{keyword}[ \t]+[^\r\n]+",
                              lambda _: f"{keyword} {run_dir / filename}", text)
        if count > 1 or (keyword in {"INPUT", "FILEBASE"} and count != 1):
            raise ValueError(f"Expected one {keyword} in {sim_file}")
    text = re.sub(r"(?m)^SET_MACRO \$\(OUTPUT_FILE_PREFIX\)\$ [^\r\n]+",
                  lambda _: f"SET_MACRO $(OUTPUT_FILE_PREFIX)$ {run_dir / 'LastRun'}", text)
    run_dir.mkdir(parents=True, exist_ok=False)
    if overrides:
        (run_dir / "input.par").write_text(par_text, encoding="utf-8")
    else:
        shutil.copyfile(source_par, run_dir / "input.par")
    local_sim = run_dir / "simfile.sim"
    local_sim.write_text(text, encoding="utf-8")
    return local_sim
