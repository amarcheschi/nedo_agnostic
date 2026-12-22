# SPDX-License-Identifier: GPL-3.0-or-later
"""Launch the installed solver, never load wgpu into Blender's Python."""

import re
import subprocess
import sys
from pathlib import Path

import bpy
from bpy.app.handlers import persistent

from . import bridge

active = None
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def command(python):
    if not python or not str(python).strip():
        return [sys.executable, "-X", "utf8", "-u", "-m", "nedo_agnostic"]
    if not Path(python).is_absolute() or not Path(python).is_file():
        raise ValueError(
            "Select the external Python executable in NeDO add-on preferences"
        )
    return [python, "-I", "-X", "utf8", "-u", "-m", "nedo_agnostic"]


def devices(python):
    result = subprocess.run(
        command(python) + ["--list-adapters"],
        check=False,
        capture_output=True,
        encoding="utf8",
        errors="replace",
        timeout=20,
        creationflags=_FLAGS,
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip().splitlines()[-1]
            if result.stderr.strip()
            else "Solver failed"
        )
    return result.stdout.strip() or "No WebGPU adapters found"


def _timing(scene):
    return (
        scene.frame_start,
        scene.frame_end,
        bridge.fps(scene),
        scene.unit_settings.scale_length,
    )


class Bake:
    def __init__(self, context, python):
        self.scene = scene = context.scene
        settings = scene.nedo
        args = command(python) + [
            "--config",
            "scene.yaml",
            "--progress",
            "--output",
            ".",
        ]
        if settings.adapter >= 0:
            args.extend(["--adapter", str(settings.adapter)])
        if settings.floor:
            args.extend(["--floor", str(settings.height)])
        self.timing = _timing(scene)
        self.coupled = settings.coupled
        self.folder = bridge.cache_dir(scene)
        settings.last_path = str(self.folder / "solver.log")
        self.template = bridge.export_scene(context, self.folder)
        try:
            with (self.folder / "solver.log").open("wb") as log:
                self.process = subprocess.Popen(
                    args,
                    cwd=self.folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=_FLAGS,
                )
        except Exception:
            self.release()
            raise
        self.progress = 0.0
        settings.status = "Starting WebGPU…"

    def release(self):
        if self.template.users == 0:
            bpy.data.meshes.remove(self.template)

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def poll(self):
        status = self.process.poll()
        with (self.folder / "solver.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 4096))
            tail = log.read().decode("utf8", errors="replace").strip()
        if status is None:
            progress = re.findall(r"^PROGRESS (\d+) (\d+)", tail, re.MULTILINE)
            if progress:
                done, total = map(int, progress[-1])
                self.progress = done / total
                self.scene.nedo.status = f"Step {done} / {total}"
            return False
        if status:
            raise RuntimeError(
                tail.splitlines()[-1] if tail else f"Solver exit {status}"
            )
        path = self.folder / "rollout.npz"
        self.scene.nedo.last_path = str(path)
        if _timing(self.scene) != self.timing:
            raise ValueError(
                "Timing or scale changed. Import the saved rollout manually"
            )
        bridge.import_rollout(
            self.scene,
            path,
            self.folder,
            include_body=self.coupled,
            template=self.template,
            intervals=self.timing[1] - self.timing[0],
        )
        self.scene.nedo.status = "Baked • hide the original garment for playback"
        return True


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def tick():
    global active
    if active is None:
        return None
    try:
        if not active.poll():
            redraw()
            return 0.25
    except Exception as exc:  # noqa: BLE001 - report failures at the Blender callback boundary
        active.stop()
        print("NeDO:", exc, active.folder)
        try:
            active.scene.nedo.status = f"Error: {exc}"
        except ReferenceError:
            pass
    job, active = active, None
    job.release()
    redraw()
    return None


@persistent
def cancel(*_):
    global active
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    if active:
        job, active = active, None
        job.stop()
        job.release()
        job.scene.nedo.status = "Bake cancelled"
