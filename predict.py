"""命令行车牌识别入口：对单张图片检测并识别车牌。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from kenshutsu import Get_Information

ROOT = Path(__file__).resolve().parent


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description='车牌检测与识别')
    parser.add_argument(
        '--source', '-s',
        default=str(ROOT / 'samples' / 'test_image.jpg'),
        help='输入图片路径',
    )
    parser.add_argument(
        '--output', '-o',
        default=str(ROOT / 'runs' / 'predict' / 'result.jpg'),
        help='结果图片保存路径',
    )
    args = parser.parse_args()

    image = read_image(Path(args.source))
    if image is None:
        raise SystemExit(f'无法读取图片: {args.source}')

    information = Get_Information()
    image, names, confs, colors = information(image)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower() or '.jpg'
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise SystemExit(f'无法写入图片: {output}')
    encoded.tofile(str(output))

    if names:
        for name, conf, color in zip(names, confs, colors):
            print(f'{name}\t{color}\tconf={conf:.4f}')
    else:
        print('未检测到车牌')
    print(f'结果已保存: {output}')


if __name__ == '__main__':
    main()
