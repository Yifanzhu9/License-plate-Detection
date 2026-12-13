"""从 CCPD 检测数据集裁剪车牌区域，生成 OCR 训练/验证用的车牌图片。"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('CCPD_ROOT', ROOT / 'data' / 'CCPD2020' / 'ccpd_green'))

provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂",
             "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W',
             'X', 'Y', 'Z', 'O']
ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
       'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'O']


def ccpd_filename_to_label(filename):
    """解析 CCPD 文件名中的车牌号。"""
    parts = filename.split('-')
    if len(parts) < 5:
        return None
    plate = parts[4]
    indexes = plate.split('_')
    if len(indexes) != 8:
        return None
    result = provinces[int(indexes[0])]
    result += alphabets[int(indexes[1])]
    result += ''.join(ads[int(i)] for i in indexes[2:])
    return result


def convert_split(split):
    src_dir = DATA_ROOT / 'det' / 'images' / split
    dst_dir = DATA_ROOT / f'lpr_{split}'
    if not src_dir.is_dir():
        raise FileNotFoundError(f'未找到图片目录: {src_dir}')
    dst_dir.mkdir(parents=True, exist_ok=True)

    num = 0
    for filename in os.listdir(src_dir):
        result = ccpd_filename_to_label(filename)
        if result is None:
            continue

        img_path = src_dir / filename
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), -1)
        if img is None:
            continue

        parts = filename.split('-')
        box = parts[2].split('_')
        box = [list(map(int, item.split('&'))) for item in box]
        xmin, ymin = box[0]
        xmax, ymax = box[1]

        img = Image.fromarray(img)
        img = img.crop((xmin, ymin, xmax, ymax))
        img = img.resize((94, 24), Image.LANCZOS)
        img = np.asarray(img)

        out_path = dst_dir / f'{result}.jpg'
        cv2.imencode('.jpg', img)[1].tofile(str(out_path))
        num += 1

    print(f'{split}: 共生成 {num} 张车牌图片 -> {dst_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='裁剪 CCPD 车牌区域，生成 OCR 数据集')
    parser.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    args = parser.parse_args()
    convert_split(args.split)
