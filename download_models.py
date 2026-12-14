"""Fetch model assets directly from their providers and verify against the lab copy."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

ROOT = Path(__file__).resolve().parent
DINO = "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/main/"
MIRROR = "https://modelscope.cn/models/IDEA-Research/grounding-dino-tiny/resolve/master/"
HAND = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HASHES = {
    "added_tokens.json": "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
    "config.json": "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
    "model.safetensors": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
    "preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
}
HAND_HASH = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def digest(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def fetch(path, urls, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and digest(path) == expected:
        print("已校验", path.name)
        return
    for url in urls:
        print("下载", url, flush=True)
        temp = NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part")
        partial = Path(temp.name)
        try:
            with temp, urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, temp, 1024 * 1024)
            if digest(partial) != expected:
                raise ValueError("文件 SHA-256 与项目版本不符")
            partial.replace(path)
            return
        except (OSError, ValueError) as error:
            print("下载失败", error)
        finally:
            partial.unlink(missing_ok=True)
    raise SystemExit(f"未能下载 {path.name}，请检查网络或手动放入 {path.parent} 后重试。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand", action="store_true", help="只下载手部跟踪模型")
    args = parser.parse_args()
    if args.hand:
        fetch(ROOT / "hand_tracking" / "hand_landmarker.task", [HAND], HAND_HASH)
    else:
        for name, checksum in HASHES.items():
            fetch(ROOT / "grounding_demo" / "model" / name, [DINO + name, MIRROR + name], checksum)
    print("模型文件校验完成。")


if __name__ == "__main__":
    main()
