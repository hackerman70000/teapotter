from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT.parent / "SIGK___Projekt_4" / "modele"
OUTPUT_DIR = PROJECT_ROOT / "output"

SOURCE_MESHES = {
    "bunny": MODELS_DIR / "bunny.obj",
    "dragon": MODELS_DIR / "dragon_small.obj",
    "armadillo": MODELS_DIR / "armadillo_small.obj",
}
TEST_MESH = MODELS_DIR / "asian_dragon_really_small.obj"
TARGET_MESH = MODELS_DIR / "teapot.obj"

TRAIN_NUM_POINTS = 4096
EVAL_NUM_POINTS = 8192
VOXEL_RESOLUTION = 64
DECIMATE_FACES = 20_000

NUM_EPOCHS = 3000
LEARNING_RATE = 1e-3
BATCH_SIZE = 4

DEVICE_MLP = "mps"
DEVICE_3D = "cpu"
