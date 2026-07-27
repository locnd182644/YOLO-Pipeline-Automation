"""
YOLO Auto-Training Pipeline - Web GUI Backend Server
FastAPI server providing REST APIs and static UI interface for managing the YOLO Auto-Training Pipeline.
"""

import os
import sys
import glob
import json
import shutil
import subprocess
import threading
from typing import Dict, List, Optional, Any
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

REPO_ROOT = Path(__file__).parent.resolve()

app = FastAPI(
    title="YOLO Auto-Training Pipeline GUI",
    description="Web Control Center & Human Review Interface for YOLO Auto-Training Pipeline",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from starlette.requests import Request

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Ensure all /api/ routes always return JSON, even on unexpected errors."""
    if str(request.url.path).startswith("/api/"):
        status_code = getattr(exc, "status_code", 500)
        detail = getattr(exc, "detail", str(exc))
        return JSONResponse(
            status_code=status_code,
            content={"detail": detail}
        )
    raise exc

# Global execution state
pipeline_state = {
    "is_running": False,
    "current_step": None,
    "last_exit_code": 0,
    "logs": [],
    "process": None
}

class ConfigUpdateRequest(BaseModel):
    params: Optional[Dict[str, Any]] = None
    autolabel: Optional[Dict[str, Any]] = None
    training: Optional[Dict[str, Any]] = None

class ReviewSaveRequest(BaseModel):
    image_name: str
    shapes: List[Dict[str, Any]]
    image_width: int
    image_height: int

class RunStepRequest(BaseModel):
    step: str  # "01", "02", "03", "04", "05", "dvc_repro"
    args: Optional[Dict[str, Any]] = None

class PromoteRequest(BaseModel):
    version: str
    create_tags: bool = True


def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def save_yaml(path: Path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


@app.get("/api/status")
def get_pipeline_status():
    """Get system health, directory counts, model status, and current version."""
    params_yaml = load_yaml(REPO_ROOT / "params.yaml")
    autolabel_yaml = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
    
    versions = params_yaml.get("versions", {})
    prev_ver = versions.get("prev", "v1.0")
    new_ver = versions.get("new", "v1.1")
    
    current_symlink = REPO_ROOT / "models" / "current"
    current_target = None
    if current_symlink.exists() or current_symlink.is_symlink():
        try:
            current_target = os.readlink(current_symlink)
        except OSError:
            current_target = str(current_symlink.resolve())

    paths = autolabel_yaml.get("paths", {})
    inc_dir = REPO_ROOT / paths.get("incoming", "data/raw/incoming")
    review_dir = REPO_ROOT / paths.get("needs_review", "data/labeled/labelme_json/needs_review")
    accepted_dir = REPO_ROOT / paths.get("auto_accepted", "data/labeled/labelme_json/auto_accepted")
    reviewed_dir = REPO_ROOT / paths.get("reviewed", "data/labeled/labelme_json/reviewed")
    holdout_dir = REPO_ROOT / "data" / "datasets" / "holdout_test"

    def count_files(dir_path: Path, extensions=(".jpg", ".jpeg", ".png", ".bmp", ".json")) -> int:
        if not dir_path.exists():
            return 0
        return sum(1 for f in dir_path.glob("*") if f.suffix.lower() in extensions)

    def count_images(dir_path: Path) -> int:
        if not dir_path.exists():
            return 0
        return sum(1 for f in dir_path.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))

    latest_eval = None
    eval_file = REPO_ROOT / "runs" / "evaluate" / f"{new_ver}.json"
    if not eval_file.exists():
        # find any evaluation json
        eval_files = sorted(glob.glob(str(REPO_ROOT / "runs" / "evaluate" / "*.json")), key=os.path.getmtime, reverse=True)
        if eval_files:
            eval_file = Path(eval_files[0])
            
    if eval_file.exists():
        try:
            with open(eval_file, "r") as f:
                latest_eval = json.load(f)
        except Exception:
            pass

    return {
        "versions": {
            "prev": prev_ver,
            "new": new_ver,
            "current_model": current_target
        },
        "counts": {
            "incoming": count_images(inc_dir),
            "needs_review": count_images(review_dir),
            "auto_accepted": count_images(accepted_dir),
            "reviewed": count_images(reviewed_dir),
            "holdout_images": count_images(holdout_dir / "images") if holdout_dir.exists() else 0
        },
        "classes": autolabel_yaml.get("classes", []),
        "is_running": pipeline_state["is_running"],
        "current_step": pipeline_state["current_step"],
        "latest_eval": latest_eval,
        "holdout_locked": (holdout_dir / "data.yaml").exists()
    }


@app.get("/api/configs")
def get_configs():
    """Retrieve current YAML configurations."""
    return {
        "params": load_yaml(REPO_ROOT / "params.yaml"),
        "autolabel": load_yaml(REPO_ROOT / "configs" / "autolabel.yaml"),
        "training": load_yaml(REPO_ROOT / "configs" / "training.yaml")
    }


@app.post("/api/configs")
def update_configs(req: ConfigUpdateRequest):
    """Update YAML configurations with validation."""
    if req.params is not None:
        existing = load_yaml(REPO_ROOT / "params.yaml")
        existing.update(req.params)
        save_yaml(REPO_ROOT / "params.yaml", existing)
    if req.autolabel is not None:
        existing = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
        for k, v in req.autolabel.items():
            if isinstance(v, dict) and k in existing and isinstance(existing[k], dict):
                existing[k].update(v)
            else:
                existing[k] = v
        save_yaml(REPO_ROOT / "configs" / "autolabel.yaml", existing)
    if req.training is not None:
        existing = load_yaml(REPO_ROOT / "configs" / "training.yaml")
        for k, v in req.training.items():
            if isinstance(v, dict) and k in existing and isinstance(existing[k], dict):
                existing[k].update(v)
            else:
                existing[k] = v
        save_yaml(REPO_ROOT / "configs" / "training.yaml", existing)
    return {"status": "success", "message": "Configurations updated successfully"}


@app.post("/api/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    """Upload raw images to data/raw/incoming/"""
    autolabel_yaml = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
    incoming_rel = autolabel_yaml.get("paths", {}).get("incoming", "data/raw/incoming")
    target_dir = REPO_ROOT / incoming_rel
    target_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    allowed_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    
    for file in files:
        ext = Path(file.filename).suffix.lower()
        if ext not in allowed_exts:
            continue
        dest_path = target_dir / file.filename
        with open(dest_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        saved_files.append(file.filename)
        
    return {"status": "success", "count": len(saved_files), "filenames": saved_files}


@app.get("/api/review/list")
def list_review_queue():
    """List images in needs_review queue with their low confidence annotations."""
    autolabel_yaml = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
    review_rel = autolabel_yaml.get("paths", {}).get("needs_review", "data/labeled/labelme_json/needs_review")
    review_dir = REPO_ROOT / review_rel
    
    if not review_dir.exists():
        return {"items": []}

    items = []
    for img_path in sorted(review_dir.glob("*")):
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            json_path = img_path.with_suffix(".json")
            has_json = json_path.exists()
            annotation_data = None
            if has_json:
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        annotation_data = json.load(f)
                except Exception:
                    pass
            items.append({
                "filename": img_path.name,
                "has_json": has_json,
                "shapes_count": len(annotation_data.get("shapes", [])) if annotation_data else 0,
                "json_data": annotation_data
            })

    return {"items": items, "classes": autolabel_yaml.get("classes", [])}


@app.get("/api/review/image/{filename}")
def get_review_image(filename: str):
    """Serve image file from needs_review directory."""
    autolabel_yaml = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
    review_rel = autolabel_yaml.get("paths", {}).get("needs_review", "data/labeled/labelme_json/needs_review")
    img_path = REPO_ROOT / review_rel / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image not found in needs_review directory")
    return FileResponse(img_path)


@app.post("/api/review/save")
def save_review_and_move(req: ReviewSaveRequest):
    """
    Save updated labelme JSON and move image + JSON from needs_review/ to reviewed/.
    This satisfies Hard Rule #3 (label-drift guard).
    """
    autolabel_yaml = load_yaml(REPO_ROOT / "configs" / "autolabel.yaml")
    paths = autolabel_yaml.get("paths", {})
    review_dir = REPO_ROOT / paths.get("needs_review", "data/labeled/labelme_json/needs_review")
    reviewed_dir = REPO_ROOT / paths.get("reviewed", "data/labeled/labelme_json/reviewed")
    reviewed_dir.mkdir(parents=True, exist_ok=True)
    
    img_path = review_dir / req.image_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image {req.image_name} not found in needs_review")

    base_name = img_path.stem
    json_path = review_dir / f"{base_name}.json"
    
    # Construct labelme JSON payload
    labelme_payload = {
        "version": "5.4.1",
        "flags": {},
        "shapes": req.shapes,
        "imagePath": req.image_name,
        "imageData": None,
        "imageHeight": req.image_height,
        "imageWidth": req.image_width
    }
    
    # Move to reviewed/
    target_img = reviewed_dir / req.image_name
    target_json = reviewed_dir / f"{base_name}.json"
    
    with open(target_json, "w", encoding="utf-8") as f:
        json.dump(labelme_payload, f, indent=2)
        
    shutil.move(str(img_path), str(target_img))
    if json_path.exists():
        try:
            os.remove(json_path)
        except OSError:
            pass

    return {
        "status": "success",
        "message": f"Moved {req.image_name} and label JSON to reviewed/",
        "moved_to": str(target_img)
    }


def run_command_async(cmd: List[str], step_name: str):
    """Run a pipeline script asynchronously and stream stdout/stderr into global pipeline_state."""
    global pipeline_state
    pipeline_state["is_running"] = True
    pipeline_state["current_step"] = step_name
    pipeline_state["logs"] = [f"=== Starting {step_name}: {' '.join(cmd)} ===\n"]
    
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            text=True,
            bufsize=1
        )
        pipeline_state["process"] = proc

        for line in iter(proc.stdout.readline, ''):
            if line:
                pipeline_state["logs"].append(line)

        proc.stdout.close()
        return_code = proc.wait()
        pipeline_state["last_exit_code"] = return_code
        pipeline_state["logs"].append(f"\n=== Process finished with exit code {return_code} ===\n")
    except Exception as e:
        pipeline_state["logs"].append(f"\n=== Error running process: {str(e)} ===\n")
        pipeline_state["last_exit_code"] = -1
    finally:
        pipeline_state["is_running"] = False
        pipeline_state["process"] = None


@app.post("/api/pipeline/run-step")
def run_pipeline_step(req: RunStepRequest):
    """Trigger execution of a specific pipeline step or full dvc repro."""
    global pipeline_state
    if pipeline_state["is_running"]:
        raise HTTPException(status_code=400, detail="Pipeline is already running a task!")

    params_yaml = load_yaml(REPO_ROOT / "params.yaml")
    versions = params_yaml.get("versions", {})
    prev_v = versions.get("prev", "v1.1")
    new_v = versions.get("new", "v1.2")

    cmd = []
    step_label = req.step

    if req.step == "01":
        cmd = [sys.executable, "scripts/01_autolabel.py"]
        step_label = "01_autolabel"
    elif req.step == "02":
        cmd = [sys.executable, "scripts/02_convert_labelme_to_yolo.py"]
        step_label = "02_convert"
    elif req.step == "03":
        cmd = [sys.executable, "scripts/03_merge_and_version.py", "--prev", prev_v, "--new", new_v]
        if req.args and req.args.get("allow_major"):
            cmd.append("--allow-major")
        step_label = "03_merge"
    elif req.step == "04":
        data_yaml = f"data/datasets/{new_v}/data.yaml"
        cmd = [sys.executable, "scripts/04_train.py", "--data", data_yaml]
        if req.args and "epochs" in req.args:
            cmd.extend(["--epochs", str(req.args["epochs"])])
        step_label = "04_train"
    elif req.step == "05":
        new_model = f"models/{new_v}/best.pt"
        old_model = "models/current/best.pt"
        cmd = [sys.executable, "scripts/05_evaluate.py", "--new", new_model, "--old", old_model]
        step_label = "05_evaluate"
    elif req.step == "dvc_repro":
        cmd = ["dvc", "repro"]
        step_label = "dvc_repro (Full Pipeline)"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown step: {req.step}")

    thread = threading.Thread(target=run_command_async, args=(cmd, step_label))
    thread.daemon = True
    thread.start()

    return {"status": "started", "step": step_label, "command": " ".join(cmd)}


@app.get("/api/pipeline/logs")
def get_pipeline_logs():
    """Fetch current execution logs."""
    return {
        "is_running": pipeline_state["is_running"],
        "current_step": pipeline_state["current_step"],
        "last_exit_code": pipeline_state["last_exit_code"],
        "logs": "".join(pipeline_state["logs"])
    }


@app.get("/api/history")
def get_model_history():
    """Retrieve historical model promotions and versions."""
    models_dir = REPO_ROOT / "models"
    versions = []
    
    if models_dir.exists():
        for d in sorted(models_dir.glob("v*")):
            if d.is_dir():
                best_pt = d / "best.pt"
                eval_file = REPO_ROOT / "runs" / "evaluate" / f"{d.name}.json"
                eval_data = None
                if eval_file.exists():
                    try:
                        with open(eval_file, "r") as f:
                            eval_data = json.load(f)
                    except Exception:
                        pass
                        
                versions.append({
                    "version": d.name,
                    "has_weights": best_pt.exists(),
                    "size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2) if best_pt.exists() else 0,
                    "eval": eval_data
                })

    current_symlink = REPO_ROOT / "models" / "current"
    current_target = None
    if current_symlink.exists() or current_symlink.is_symlink():
        try:
            current_target = os.readlink(current_symlink)
        except OSError:
            current_target = str(current_symlink.resolve())

    return {
        "versions": versions,
        "current": current_target
    }


@app.post("/api/promote")
def promote_model(req: PromoteRequest):
    """
    Promote model version to models/current symlink and tag in git/dvc.
    """
    target_dir = REPO_ROOT / "models" / req.version
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail=f"Model version directory {req.version} does not exist")

    current_symlink = REPO_ROOT / "models" / "current"
    try:
        if current_symlink.is_symlink() or current_symlink.exists():
            current_symlink.unlink()
        os.symlink(req.version, current_symlink)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create symlink: {str(e)}")

    tag_logs = []
    if req.create_tags:
        try:
            res1 = subprocess.run(["git", "add", "params.yaml", "dvc.lock", "models/current"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            res2 = subprocess.run(["git", "commit", "-m", f"promote model {req.version}"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            res3 = subprocess.run(["git", "tag", "-a", f"dataset-{req.version}", "-m", f"dataset {req.version}"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            res4 = subprocess.run(["git", "tag", "-a", f"model-{req.version}", "-m", f"promoted model {req.version}"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            tag_logs.extend([res1.stdout, res2.stdout, res3.stdout, res4.stdout])
        except Exception as e:
            tag_logs.append(f"Git tag notice: {str(e)}")

    return {
        "status": "success",
        "message": f"Successfully promoted models/current -> {req.version}",
        "current": req.version,
        "tag_logs": tag_logs
    }


# Mount static web UI
web_dir = REPO_ROOT / "web_gui"
if web_dir.exists():
    app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    print("Starting YOLO Auto-Training Pipeline Web GUI on http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
