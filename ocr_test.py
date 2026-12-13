"""在 CCPD 车牌裁剪验证集上评估 OCR 识别准确率。"""

import os
from pathlib import Path

import cv2
import numpy as np

from ocr_explorer import Explorer

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('CCPD_ROOT', ROOT / 'data' / 'CCPD2020' / 'ccpd_green'))
FOLDER = DATA_ROOT / 'lpr_val'


def main():
    if not FOLDER.is_dir():
        raise FileNotFoundError(
            f'未找到验证集目录: {FOLDER}\n'
            '请先运行 pre.py --split val，或设置环境变量 CCPD_ROOT。'
        )

    explorer = Explorer()
    yes = 0
    count = 0

    for filename in os.listdir(FOLDER):
        file_path = FOLDER / filename
        plate = cv2.imdecode(np.fromfile(str(file_path), dtype=np.uint8), -1)
        if plate is None:
            continue

        plate = cv2.cvtColor(plate, cv2.COLOR_RGB2BGR)
        plate = cv2.resize(plate, (144, 48))

        label = Path(filename).stem
        prediction = explorer(plate)
        if prediction == label:
            yes += 1
        elif count - yes < 10:
            print(f'识别错误: {label} -> {prediction}')
        count += 1

    if count == 0:
        print('验证集为空')
        return

    print(f'整牌准确率: {yes}/{count} = {yes / count:.2%}')


if __name__ == '__main__':
    main()
