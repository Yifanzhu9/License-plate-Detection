import os
import sys
from pathlib import Path

import numpy
import torch
from PIL import Image, ImageDraw, ImageFont

FILE = Path(__file__).resolve()
ROOT = FILE.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from yolov5.models.common import DetectMultiBackend
from yolov5.utils.general import check_img_size, cv2, non_max_suppression
from yolov5.utils.torch_utils import select_device

from read_plate import ReadPlate

WEIGHTS = ROOT / 'weights' / 'plate_detect_best.pt'


class Kenshutsu(object):
    """基于 YOLOv5 的车牌检测器。"""

    def __init__(self, is_cuda=True):
        device = 'cuda:0' if is_cuda and torch.cuda.is_available() else 'cpu'
        if not WEIGHTS.exists():
            raise RuntimeError(f'Model parameters not found: {WEIGHTS}')

        self.device = select_device(device)
        self.model = DetectMultiBackend(str(WEIGHTS), device=self.device)
        imgsz = (640, 640)
        stride, pt = self.model.stride, self.model.pt
        imgsz = check_img_size(imgsz, s=stride)
        bs = 1
        self.model.warmup(imgsz=(1 if pt else bs, 3, *imgsz))
        self.agnostic_nms = False
        self.classes = None
        self.iou_thres = 0.45
        self.conf_thres = 0.25

    def __call__(self, image):
        h, w, _ = image.shape
        image, h2, w2, fx = self.square_picture(image, 640)
        image_tensor = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = numpy.transpose(image_tensor, axes=(2, 0, 1)) / 255
        image_tensor = torch.from_numpy(image_tensor).float().to(self.device)
        image_tensor = image_tensor.unsqueeze(0)
        pred = self.model(image_tensor)
        pred = non_max_suppression(
            pred, self.conf_thres, self.iou_thres, self.classes,
            self.agnostic_nms, max_det=1000
        )[0]
        boxes = pred.cpu()
        result = []
        for box in boxes:
            x1, y1, x2, y2, the, c = box
            x1 = max(0, int((x1 - (640 // 2 - w2 // 2)) / fx))
            y1 = max(0, int((y1 - (640 // 2 - h2 // 2)) / fx))
            x2 = min(w, int((x2 - (640 // 2 - w2 // 2)) / fx))
            y2 = min(h, int((y2 - (640 // 2 - h2 // 2)) / fx))
            result.append([x1, y1, x2, y2, the, c])
        return result

    @staticmethod
    def square_picture(image, image_size):
        h1, w1, _ = image.shape
        max_len = max(h1, w1)
        if max_len >= image_size:
            fx = image_size / max_len
            fy = image_size / max_len
            image = cv2.resize(image, None, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
            h2, w2, _ = image.shape
            background = numpy.zeros((image_size, image_size, 3), dtype=numpy.uint8)
            background[:, :, :] = 127
            s_h = image_size // 2 - h2 // 2
            s_w = image_size // 2 - w2 // 2
            background[s_h:s_h + h2, s_w:s_w + w2] = image
            return background, h2, w2, fx
        else:
            h2, w2, _ = image.shape
            background = numpy.zeros((image_size, image_size, 3), dtype=numpy.uint8)
            background[:, :, :] = 127
            s_h = image_size // 2 - h2 // 2
            s_w = image_size // 2 - w2 // 2
            background[s_h:s_h + h2, s_w:s_w + w2] = image
            return background, h2, w2, 1


def _load_font(size):
    """加载中文字体，优先使用 Windows 自带字体，可用 LP_FONT 环境变量覆盖。"""
    env_font = os.environ.get('LP_FONT')
    windir = Path(os.environ.get('WINDIR', r'C:\Windows'))
    candidates = [
        Path(env_font) if env_font else None,
        windir / 'Fonts' / 'simsun.ttc',
        windir / 'Fonts' / 'msyh.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return ImageFont.truetype(str(candidate), size, encoding='utf-8')
        except OSError:
            continue
    raise RuntimeError(
        '未找到中文字体，请设置环境变量 LP_FONT 指向可用的 .ttf/.ttc 字体文件'
    )


def DrawChinese(img, text, positive, fontSize=100, fontColor=(255, 0, 0)):
    """在 OpenCV 图像上绘制中文。"""
    cv2img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pilimg = Image.fromarray(cv2img)
    draw = ImageDraw.Draw(pilimg)
    font = _load_font(fontSize)
    draw.text(positive, text, fontColor, font=font)
    cv2charimg = cv2.cvtColor(numpy.array(pilimg), cv2.COLOR_RGB2BGR)
    return cv2charimg


class Get_Information(object):
    """检测车牌并调用 OCR 识别，返回绘制好结果框的图像和识别信息。"""

    def __init__(self):
        self.detecter = Kenshutsu()
        self.read_plate = ReadPlate()

    def __call__(self, image):
        boxes = self.detecter(image)
        if len(boxes) == 0:
            return image, [], [], []

        plate_names = []
        thes = []
        for box in boxes:
            x1, y1, x2, y2, the, _ = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = image[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            result = self.read_plate(plate_crop, [x1, y1, x2, y2])
            plate_name = result[0][0]
            plate_names.append(plate_name)
            thes.append(float(the))

            image = cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            image = DrawChinese(image, plate_name, (x1, y2))

        colors = []
        for plate_name in plate_names:
            if len(plate_name) == 8:
                colors.append('Green')
            elif len(plate_name) == 7:
                colors.append('Blue')
            else:
                colors.append('Unknown license plate')

        return image, plate_names, thes, colors


if __name__ == '__main__':
    sample = ROOT / 'samples' / 'test_image.jpg'
    image = cv2.imread(str(sample))
    if image is None:
        raise SystemExit(f'无法读取示例图片: {sample}')

    information = Get_Information()
    image, names, confs, colors = information(image)
    print(names)
    print(colors)
    cv2.imshow('result', image)
    cv2.waitKey(0)
