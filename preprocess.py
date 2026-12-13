"""把 CCPD 文件名中的车牌框转换为 YOLO 格式的 txt 标签。"""

import os
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('CCPD_ROOT', ROOT / 'data' / 'CCPD2020' / 'ccpd_green'))


def txt_translate(image_dir, label_dir):
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)

    for filename in os.listdir(image_dir):
        if filename.endswith('.txt'):
            continue

        parts = filename.split('-')
        if len(parts) < 3:
            continue

        subname = parts[2]
        try:
            lt, rb = subname.split('_', 1)
            lx, ly = lt.split('&', 1)
            rx, ry = rb.split('&', 1)
            lx, ly, rx, ry = int(lx), int(ly), int(rx), int(ry)
        except ValueError:
            continue

        image_path = image_dir / filename
        img = cv2.imread(str(image_path))
        if img is None:
            os.remove(image_path)
            continue

        width = rx - lx
        height = ry - ly
        cx = lx + width / 2
        cy = ly + height / 2

        width = width / img.shape[1]
        height = height / img.shape[0]
        cx = cx / img.shape[1]
        cy = cy / img.shape[0]

        # 绿牌是第 0 类
        with open(label_dir / f'{Path(filename).stem}.txt', 'w') as f:
            f.write(f'0 {cx} {cy} {width} {height}')


if __name__ == '__main__':
    for split in ['train', 'val', 'test']:
        txt_translate(
            DATA_ROOT / 'det' / 'images' / split,
            DATA_ROOT / 'det' / 'labels' / split,
        )
    print('标签转换完成')
