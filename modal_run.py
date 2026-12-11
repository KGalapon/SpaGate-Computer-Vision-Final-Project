import modal

app = modal.App("SpaGate-YOLO")
vol = modal.Volume.from_name("SpaGate-YOLO")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "ultralytics", "pandas", "numpy", "psutil")
    # local code goes over the old files inside project.tar
    .add_local_dir("model", "/overlay/model", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file("config.py", "/overlay/config.py")
    .add_local_file("train.py", "/overlay/train.py")
    .add_local_file("fog_training.py", "/overlay/fog_training.py")
    .add_local_file("evaluate.py", "/overlay/evaluate.py")
    .add_local_file("logger.py", "/overlay/logger.py")
    .add_local_file("datasets/dataset_class.py", "/overlay/datasets/dataset_class.py")
)


def aug_label(aug):
    # noaug, aug (fog, sensor, geom), aug+color (plus optional groups), or for example aug-fog+geom
    if aug == "all":
        aug = "fog,sensor,geom"
    groups = sorted(g for g in aug.split(",") if g in ("fog", "sensor", "geom", "haze", "color", "wsensor"))
    if not groups:
        return "noaug"
    standard = {"fog", "sensor", "geom"}
    if standard <= set(groups):
        return "aug" + "".join("+" + g for g in groups if g not in standard)
    return "aug-" + "+".join(groups)


def unpack_dataset_archive(archive, target, work_dir):
    # the folder that holds annotations/ is the dataset, with or without a top-level folder in the archive
    import os, shutil
    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir)
    shutil.unpack_archive(archive, work_dir)
    root = work_dir
    for dirpath, dirnames, _ in os.walk(work_dir):
        if "annotations" in dirnames:
            root = dirpath
            break
    else:
        raise FileNotFoundError(f"no annotations folder found inside {archive}")
    shutil.move(root, target)
    shutil.rmtree(work_dir, ignore_errors=True)


@app.function(
    image=image,
    gpu=["A100-80GB", "H100"],
    cpu=8,
    timeout=8 * 60 * 60,
    volumes={"/data": vol},
)
def run(seeds: str = "42", aug: str = "fog,sensor,geom", epochs: int = 30, dataset: str = "fog_416", sampling: str = "none"):
    import os, sys, shutil, tarfile, subprocess, threading, time

    assert dataset in ("fog_416", "combined"), "dataset must be fog_416 or combined"
    assert sampling in ("none", "rare"), "sampling must be none or rare"

    proj = "/tmp/proj"
    if not os.path.exists(proj):
        print("extracting...", flush=True)
        with tarfile.open("/data/project.tar") as t:
            t.extractall(proj)

    # the combined dataset is not in project.tar, it comes from the Volume (a folder or a .zip / .tar of it)
    if dataset == "combined" and not os.path.isdir(f"{proj}/datasets/combined_dataset"):
        target = f"{proj}/datasets/combined_dataset"
        volume_folder = "/data/datasets/combined_dataset"
        archives = [f"{where}/combined_dataset.{ext}" for where in ("/data/datasets", "/data") for ext in ("zip", "tar")]
        found = [a for a in archives if os.path.exists(a)]
        if os.path.isdir(volume_folder):
            print(f"copying the combined dataset from {volume_folder} ...", flush=True)
            shutil.copytree(volume_folder, target)
        elif found:
            print(f"extracting the combined dataset from {found[0]} ...", flush=True)
            unpack_dataset_archive(found[0], target, f"{proj}/_unpack")
        else:
            raise FileNotFoundError("datasets/combined_dataset is not in project.tar and the Volume has none of: " + ", ".join([volume_folder] + archives))

    shutil.copytree("/overlay", proj, dirs_exist_ok=True)
    print("overlaid:", sorted(os.listdir("/overlay")), sorted(os.listdir("/overlay/model")), flush=True)
    subprocess.run("grep -n 'DET_BATCH_SIZE\\|DET_NUM_EPOCHS\\|DET_LR \\|YOLO_WEIGHTS' config.py", shell=True, cwd=proj)

    results_src = os.path.join(proj, "results")

    def sync():
        if os.path.exists(results_src):
            shutil.copytree(results_src, "/data/results", dirs_exist_ok=True)
        vol.commit()

    # save the results to the Volume every 5 minutes
    stop = threading.Event()

    def periodic_sync():
        while not stop.wait(300):
            try:
                sync()
                print("[sync] results saved to volume", flush=True)
            except Exception as e:
                print(f"[sync] failed: {e}", flush=True)

    threading.Thread(target=periodic_sync, daemon=True).start()

    os.chdir(proj)
    env = {
        **os.environ,
        "PYTHONPATH": proj,
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "SEEDS": seeds,
        "EPOCHS": str(epochs),
        "AUG": aug,
        "DATASET": dataset,
        "SAMPLING": sampling,
        "RUN_TAG": f"F_{aug_label(aug)}",
    }
    print(f"seeds {seeds} | aug {aug} | epochs {epochs} | dataset {dataset} | sampling {sampling}", flush=True)

    start = time.time()
    try:
        subprocess.run([sys.executable, "-u", "fog_training.py"], check=True, env=env)
    finally:
        # final save, even if training crashed (not if modal kills the container)
        stop.set()
        sync()
        print(f"total time: {(time.time() - start) / 3600:.2f} h", flush=True)


@app.local_entrypoint()
def main(seeds: str = "42", aug: str = "fog,sensor,geom", epochs: int = 30, dataset: str = "fog_416", sampling: str = "none"):
    run.remote(seeds, aug, epochs, dataset, sampling)