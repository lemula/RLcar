#!/usr/bin/env python3
"""Build and validate this Actor's FP32 TensorRT engine on the target Jetson."""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name} checksum mismatch")
    return actual


def verify_bundle(directory):
    deployment_path = directory / "deployment_config.json"
    meta_path = directory / "onnx_export.json"
    probe_path = directory / "tensorrt_validation_inputs.json"
    deployment = read_json(deployment_path)
    meta = read_json(meta_path)
    probes = read_json(probe_path)
    actor_hash = checked_hash(directory / "actor.pt", deployment["actor_sha256"])
    if meta["actor_sha256"] != actor_hash:
        raise ValueError("ONNX export is linked to a different Actor")
    checked_hash(deployment_path, meta["deployment_config_sha256"])
    onnx_hash = checked_hash(directory / "actor.onnx", meta["onnx_sha256"])
    checked_hash(probe_path, meta["tensorrt_validation_inputs_sha256"])
    if (probes["onnx_sha256"] != onnx_hash
            or probes["input_shape"] != [1, deployment["obs_dim"]] or probes["output_shape"] != [1, 1]
            or any(meta[key] != probes[key] for key in ("input_name", "input_shape", "output_name", "output_shape"))
            or meta["input_dtype"] != "float32" or meta["output_dtype"] != "float32"
            or meta["output_semantics"] != "normalized_residual_target"):
        raise ValueError("Inconsistent ONNX and TensorRT validation contract")
    return meta, probes, sha256(meta_path)


def locate_trtexec(explicit):
    if explicit is not None:
        return explicit.expanduser().resolve(strict=True)
    executable = shutil.which("trtexec")
    if executable:
        return Path(executable)
    for candidate in (Path("/usr/src/tensorrt/bin/trtexec"), Path("/usr/bin/trtexec")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError("trtexec is required. Install the package supplied with this Jetson's TensorRT release.")


def run_command(executable, arguments, directory, log_path, timeout):
    with log_path.open("wb") as log:
        result = subprocess.run([str(executable), *arguments], cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"trtexec failed with exit code {result.returncode}. See {log_path}")


def read_action(path, expected_name, expected_shape):
    outputs = read_json(path)
    if len(outputs) != 1 or outputs[0]["name"] != expected_name:
        raise ValueError("TensorRT returned an unexpected output tensor")
    output = outputs[0]
    shape = [int(item) for item in re.findall(r"\d+", output["dimensions"])]
    values = output["values"]
    if shape != expected_shape or len(values) != 1 or not math.isfinite(values[0]):
        raise ValueError("TensorRT returned an invalid action or shape")
    return float(values[0])


def build(directory, executable, meta, probes, onnx_meta_hash):
    engine_path = directory / "actor_fp32.plan"
    manifest_path = directory / "tensorrt_export.json"
    if engine_path.exists() or manifest_path.exists():
        if engine_path.is_file() and manifest_path.is_file():
            existing = read_json(manifest_path)
            checked_hash(engine_path, existing["engine_sha256"])
            if existing["onnx_export_sha256"] == onnx_meta_hash:
                print(f"Engine files already exist with matching hashes: {engine_path}")
                return
        raise FileExistsError("Engine files are incomplete or refer to another export; build in a clean copy of the model directory")

    compile_log = directory / "tensorrt_build.log"
    validation_log = directory / "tensorrt_validation.log"
    with tempfile.TemporaryDirectory(prefix=".tensorrt-", dir=directory) as temporary:
        work = Path(temporary)
        engine = work / engine_path.name
        flags = [f"--onnx={directory / 'actor.onnx'}", f"--saveEngine={engine}", "--noTF32", "--skipInference"]
        run_command(executable, flags, work, compile_log, timeout=1800)
        if engine.stat().st_size == 0:
            raise ValueError("TensorRT produced an empty engine file")

        validated = []
        validation_chunks = []
        for index, sample in enumerate(probes["samples"]):
            raw = base64.b64decode(sample["obs_fp32_le_base64"], validate=True)
            if len(raw) != 4 * math.prod(meta["input_shape"]):
                raise ValueError("TensorRT probe size does not match the FP32 input shape")
            input_path = work / f"probe_{index}.bin"
            input_path.write_bytes(raw)
            output_path = work / f"probe_{index}.json"
            probe_log = work / f"probe_{index}.log"
            try:
                run_command(executable, [f"--loadEngine={engine}",
                                         f"--loadInputs={meta['input_name']}:{input_path}",
                                         f"--exportOutput={output_path}",
                                         "--iterations=1", "--warmUp=0", "--duration=0"],
                            work, probe_log, timeout=120)
            finally:
                if probe_log.is_file():
                    validation_chunks.append(probe_log.read_bytes())
                    validation_log.write_bytes(b"\n\n".join(validation_chunks))
            expected = float(sample["expected_action"])
            actual = read_action(output_path, meta["output_name"], meta["output_shape"])
            abs_error = abs(actual - expected)
            if abs_error > probes["abs_tolerance"]:
                raise ValueError(f"TensorRT probe {index} error {abs_error:g} exceeds tolerance. See {validation_log}")
            validated.append({"expected": expected, "actual": actual, "abs_error": abs_error})
        if not validated:
            raise ValueError("No target inference probes ran")

        log_text = compile_log.read_text(encoding="utf-8", errors="replace")
        version_line = re.search(r"TensorRT version:\s*([\d.]+)", log_text)
        version_banner = re.search(r"\[TensorRT v([\d.]+)\]", log_text)
        if version_line is None and version_banner is None:
            raise ValueError("Unable to identify TensorRT version from the build log")
        device_tree = Path("/proc/device-tree/model")
        l4t_release = Path("/etc/nv_tegra_release")
        engine_meta = {
            "format_version": 1,
            "model_name": meta["model_name"],
            "engine_filename": engine_path.name,
            "engine_sha256": sha256(engine),
            "precision": "fp32",
            "tf32": False,
            "actor_filename": "actor.pt",
            "actor_sha256": meta["actor_sha256"],
            "deployment_config_sha256": meta["deployment_config_sha256"],
            "onnx_filename": "actor.onnx",
            "onnx_sha256": meta["onnx_sha256"],
            "onnx_export_sha256": onnx_meta_hash,
            "source_checkpoint_sha256": meta["source_checkpoint_sha256"],
            **{key: meta[key] for key in ("input_name", "input_shape", "input_dtype",
                                        "output_name", "output_shape", "output_dtype", "output_semantics")},
            "tensorrt_version": (version_line or version_banner).group(1),
            "target_arch": platform.machine(),
            "target_device": device_tree.read_bytes().rstrip(b"\0").decode() if device_tree.is_file() else None,
            "l4t_release": l4t_release.read_text().splitlines()[0] if l4t_release.is_file() else None,
            "validation": {
                "engine_deserialized_and_executed": True,
                "abs_tolerance": probes["abs_tolerance"],
                "max_abs_error": max(check["abs_error"] for check in validated),
                "probes": validated,
            },
        }
        staged_manifest = work / manifest_path.name
        staged_manifest.write_text(json.dumps(engine_meta, indent=2) + "\n", encoding="utf-8")
        if engine_path.exists() or manifest_path.exists():
            raise FileExistsError("Engine files appeared during export")
        os.replace(engine, engine_path)
        try:
            os.replace(staged_manifest, manifest_path)
        except OSError:
            engine_path.unlink()
            raise
    print(f"Validated FP32 engine: {engine_path}")
    print(f"TensorRT metadata: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--trtexec", type=Path)
    parser.add_argument("--verify-inputs", action="store_true", help="Check bundle hashes without building an engine")
    args = parser.parse_args()
    directory = args.model_dir.expanduser().resolve()
    meta, probes, onnx_meta_hash = verify_bundle(directory)
    if args.verify_inputs:
        print(f"Actor, deployment metadata, ONNX and inference-probe hashes match: {directory}")
        return
    if platform.machine() not in ("aarch64", "arm64"):
        raise RuntimeError("Build this engine on the target Jetson. This host is not ARM64.")
    executable = locate_trtexec(args.trtexec)
    lock = directory / ".building_tensorrt"
    lock.mkdir()
    try:
        build(directory, executable, meta, probes, onnx_meta_hash)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
