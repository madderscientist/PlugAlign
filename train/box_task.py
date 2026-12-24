"""The original 2B Box prompt and label contract, shared by training, evaluation and HTTP."""
import json
from pathlib import Path

from socket_quad import grid_point

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_LORA_DIR = Path(__file__).resolve().parents[1] / "local_eval/mixed_79_box_2b_r64_step020000_lora"
MAX_NEW_TOKENS = 96

SYSTEM_PROMPT = (
    "You are a robotic wrist-camera visual alignment estimator. "
    "Output ONLY a single compact JSON object with no explanation or markdown."
)
IMAGE_QUAD_PROMPT = (
    "Wrist-camera view of a plug touching a panel. Locate its contact tip center and the matching "
    "socket's smallest axis-centered square enclosing the mating openings and keys, excluding the outer rim. "
    "Project the square, then jointly match its corners to the image corners in counterclockwise "
    "order: bottom-left, bottom-right, top-right, top-left. Minimize total squared distance.\n"
    'Output ONLY JSON: {"plug":[x,y],"socket_quad":[[x,y],[x,y],[x,y],[x,y]],"yaw_deg":int}\n'
    "Integer image coordinates: top-left (0,0), bottom-right (1000,1000). Keep off-image corners "
    "negative or above 1000. Yaw to align plug to socket: [-45,45] degrees, CCW positive facing the panel."
)


def make_prompt_text(processor):
    return processor.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": IMAGE_QUAD_PROMPT + "\n"}, {"type": "image"}]},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def target_json(meta):
    size = meta["resolution"]
    return json.dumps({
        "plug": [max(0, min(1000, v)) for v in grid_point(meta["tip_px"], size)],
        "socket_quad": [grid_point(p, size) for p in meta["socket_quad_px"]],
        "yaw_deg": round(meta["yaw_deg"]),
    }, separators=(",", ":"))


def parse_prediction(text: str) -> dict | None:
    """Validate the JSON contract separately from the geometry of the four corners."""
    def point(p):
        return isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p)

    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict) or obj.keys() != {"plug", "socket_quad", "yaw_deg"}:
        return None
    plug, quad, yaw = obj["plug"], obj["socket_quad"], obj["yaw_deg"]
    if not point(plug) or not all(0 <= v <= 1000 for v in plug):
        return None
    if not isinstance(quad, list) or len(quad) != 4 or not all(map(point, quad)):
        return None
    if type(yaw) is not int or not -45 <= yaw <= 45:
        return None
    return obj
