import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "model"
RESULTS_DIR = BASE_DIR / "results"


#DATASET
# env DATASET: fog_416 (default) or combined (fog_416 + the XWOD bad weather images in datasets/combined_dataset)
DATASET = os.environ.get("DATASET", "fog_416")
assert DATASET in ("fog_416", "combined"), "DATASET must be fog_416 or combined"
DATASET_FOLDERS = {"fog_416": "fog_416", "combined": "combined_dataset"}

FOG_DIR = DATASETS_DIR / DATASET_FOLDERS[DATASET]
FOG_SPLIT_FILES = {
    "train": "train_clean.txt",
    "test_foggy": "test_foggy.txt",
    "test_clean": "test_clean.txt",
    "rtts": "rtts_test.txt",
}
BASE_TEST_SPLITS = ["test_foggy", "test_clean", "rtts"]


def find_weather_names(prefix):
    # the combined dataset has one annotation file per weather (train_dust.txt, test_dust.txt, ...)
    annotations_dir = FOG_DIR / "annotations"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"{annotations_dir} not found, DATASET={DATASET} needs the folder {FOG_DIR}")
    names = []
    for path in sorted(annotations_dir.glob(f"{prefix}_*.txt")):
        name = path.stem[len(prefix) + 1:]
        if name not in ("clean", "foggy"):
            names.append(name)
    return names


WEATHER_TRAIN_SPLITS = []
WEATHER_TEST_SPLITS = []
if DATASET == "combined":
    for _weather in find_weather_names("train"):
        FOG_SPLIT_FILES[f"train_{_weather}"] = f"train_{_weather}.txt"
        WEATHER_TRAIN_SPLITS.append(f"train_{_weather}")
    for _weather in find_weather_names("test"):
        FOG_SPLIT_FILES[f"test_{_weather}"] = f"test_{_weather}.txt"
        WEATHER_TEST_SPLITS.append(f"test_{_weather}")
    assert WEATHER_TRAIN_SPLITS and WEATHER_TEST_SPLITS, f"no train_<weather>.txt or test_<weather>.txt files in {FOG_DIR / 'annotations'}"
FOG_TEST_SPLITS = BASE_TEST_SPLITS + WEATHER_TEST_SPLITS

# each main score is one mAP over all the images of its splits together
MAIN_SCORES = {
    "clean": ["test_clean"],
    "foggy": ["test_foggy"],
    "bad_weather": WEATHER_TEST_SPLITS,
}
FOG_BETAS = ["0.05", "0.06", "0.07", "0.08", "0.09", "0.10", "0.11", "0.12", "0.13", "0.14"]
FOGGY_PROB = 2 / 3
NUM_WORKERS = 6


#AUGMENTATION (train split only)
# env AUG: "fog,sensor,geom" is the default, "none" turns everything off, "all" = the default three
# optional groups, only on when named: haze, color, wsensor
_aug_text = os.environ.get("AUG", "fog,sensor,geom")
if _aug_text == "all":
    _aug_text = "fog,sensor,geom"
AUG_GROUPS = {g for g in _aug_text.split(",") if g in ("fog", "sensor", "geom", "haze", "color", "wsensor")}
AUG_FOG = "fog" in AUG_GROUPS
AUG_SENSOR = "sensor" in AUG_GROUPS
AUG_GEOM = "geom" in AUG_GROUPS
AUG_HAZE = "haze" in AUG_GROUPS     # wider fog colours so it also looks like dust or smoke, needs fog
AUG_COLOR = "color" in AUG_GROUPS
AUG_WEATHER_SENSOR = "wsensor" in AUG_GROUPS  # sensor effects on the real XWOD images too

# fog: I = J * t + A * (1 - t), t = exp(-tau), tau grows from the bottom of the image to the top
AUG_CUSTOM_FOG_PROB = 0.5           # share of the foggy samples with our own fog, the rest use the pre-rendered fog
AUG_FOG_TAU_NEAR = (0.0, 0.5)
AUG_FOG_TAU_FAR = (1.0, 3.0)        # tau = 3 means t = 0.05
AUG_FOG_GRADIENT_GAMMA = (0.7, 1.5)
AUG_FOG_NOISE_AMOUNT = (0.0, 0.4)
AUG_AIRLIGHT_RANGE = (0.5, 0.85)
AUG_AIRLIGHT_TINT = 0.05

# sensor, on the foggy samples
AUG_BLUR_PROB = 0.3
AUG_BLUR_SIGMA = (0.3, 1.2)
AUG_NOISE_PROB = 0.3
AUG_NOISE_SIGMA = (0.0, 0.02)
AUG_JPEG_PROB = 0.3
AUG_JPEG_QUALITY = (40, 90)

# geometric, on every training image
AUG_CROP_PROB = 0.5
AUG_CROP_SIDE = (0.6, 1.0)
AUG_AFFINE_PROB = 0.5
AUG_AFFINE_SCALE = (0.6, 1.15)      # below 1 zooms out, the border is filled with the letterbox grey
AUG_AFFINE_ROTATE = 5.0
AUG_AFFINE_SHEAR = 3.0
AUG_AFFINE_TRANSLATE = 0.1
AUG_BOX_MIN_SIDE = 2.0
AUG_BOX_MIN_VISIBLE = 0.3

# haze group, replaces AUG_AIRLIGHT_RANGE and AUG_AIRLIGHT_TINT
AUG_HAZE_AIRLIGHT_RANGE = (0.3, 0.9)
AUG_HAZE_AIRLIGHT_TINT = 0.15

# color group
AUG_COLOR_PROB = 0.8
AUG_COLOR_BRIGHTNESS = (0.7, 1.3)
AUG_COLOR_CONTRAST = (0.7, 1.3)
AUG_COLOR_SATURATION = (0.6, 1.4)
AUG_COLOR_GAMMA = (0.7, 1.4)
AUG_COLOR_CAST = 0.15


#SAMPLING
# env SAMPLING: none = plain shuffle, rare = repeat factor sampling
# rare: classes in less than SAMPLE_RARE_THRESHOLD of the images are drawn more often, repeat factor = sqrt(threshold / share)
SAMPLING = os.environ.get("SAMPLING", "none")
assert SAMPLING in ("none", "rare"), "SAMPLING must be none or rare"
SAMPLE_RARE_THRESHOLD = 0.3         # 0.1 gave no boost to bicycle (11%) and motorcycle (11%)
SAMPLE_MAX_REPEAT = 4.0


#TRAINING
CLASS_NAMES = ["person", "car", "bus", "bicycle", "motorcycle"]
DET_NUM_CLASSES = 5
YOLO_WEIGHTS = "yolov8n.pt"
DET_BATCH_SIZE = 32
DET_NUM_EPOCHS = int(os.environ.get("EPOCHS", "30"))
DET_LR = 3e-4
DET_LR_MIN = 1e-6
DET_WEIGHT_DECAY = 0
DET_GRAD_CLIP = 1.0
GATE_LR_MULT = 0.1                  # the gates saturate fast with Adam, so they get a lower lr
DEVICE = "cuda"
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
RUN_TAG = os.environ.get("RUN_TAG", "local")

EVAL_CONF = 0.001
EVAL_NMS_IOU = 0.6
EVAL_MAX_DET = 100
EVAL_IOU = 0.5


#MODEL
EMB = 64
ENCODER_INPUT_SIZE = 256
ENCODER_CHANNELS = [3, 16, 32, 32, 32, 32]
LEAKY_SLOPE = 0.1
PARAM_HIDDEN_DIM = 128

GATE_CHANNELS = 16
GATE_SCALE = 0.5
GATE_DETACH_FILTER = True

CONTRAST_NUM_SEGMENTS = 11

KERNEL_SIZE = 9
KERNEL_SCALE = 0.1

DEFOG_PATCH_SIZE = 15
DEFOG_MIN_TRANSMISSION = 0.1
DEFOG_MIN_AIRLIGHT = 0.1
DEFOG_TOP_FRACTION = 0.001
DEFOG_MAX_OMEGA = 0.95
DEFOG_INIT_RAW = -4.0               # omega starts near 0

HOMO_PAD = 32
HOMO_CUTOFF_RANGE = (0.01, 0.3)
HOMO_GAIN_LOW_RANGE = (0.3, 1.5)
HOMO_GAIN_HIGH_RANGE = (0.7, 2.5)
HOMO_INIT_CUTOFF = 0.05
HOMO_INIT_GAIN_LOW = 1.0
HOMO_INIT_GAIN_HIGH = 1.0

HIST_NUM_BINS = 256

AOD_CHANNELS = 8
AOD_K_MAX = 4.0                     # K stays between 1 / 4 and 4
AOD_B_RANGE = 0.3                   # b stays between 0.7 and 1.3