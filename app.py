from importlib.util import find_spec
import ocr
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from ocr import root, read_plate
from filters import methods
import cv2
import numpy as np
from PySide6.QtCore import Qt, QRect, QTimer, Signal
from PySide6.QtGui import (
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPixmap,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPen,
    QShortcut,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QSlider,
    QWidget,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QComboBox,
)

ink = '#121519'
paper = '#f6efdc'
gold = '#ffbd26'
names = [
    'CLAHE',
    'Gamma',
    'Unsharp',
    'Wiener',
    'Combined',
    'Histogram',
    'Median',
    'Gaussian',
]
center = Qt.AlignCenter


def label(p, rect, text, size, color, family='Montserrat', align=center):
    font = QFont(family)
    if family == 'Barlow Condensed':
        font.setLetterSpacing(QFont.AbsoluteSpacing, 1.15)
    font.setPixelSize(size)
    font.setBold(family != 'Bebas Neue')
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(rect, align, text)


def pixmap(gray):
    h, w = gray.shape
    return QPixmap.fromImage(
        QImage(gray.data, w, h, gray.strides[0], QImage.Format_Grayscale8).copy()
    )


class Lineup(QWidget):
    ready = Signal(int, int, str)

    def __init__(self):
        super().__init__()
        for path in (root / 'fonts').glob('*.ttf'):
            QFontDatabase.addApplicationFont(str(path))
        font_id = QFontDatabase.addApplicationFont(str(root / 'PlateSC.otf'))
        families = QFontDatabase.applicationFontFamilies(font_id)
        self.plate_font = families[0] if families else 'Microsoft YaHei'
        self.logo = QPixmap(str(root / 'logo.png'))
        self.setWindowIcon(QIcon(self.logo))
        self.setWindowTitle('LPRNET')
        self.compare = False
        self.fade = [0.0] * 5
        self.setMinimumSize(845, 585)
        self.resize(
            min(1160, self.screen().availableGeometry().width() - 30),
            min(840, self.screen().availableGeometry().height() - 65),
        )
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setStyleSheet("""
        QPushButton,QComboBox {background:#252a30;color:#fff4dd;font:bold 13px "Montserrat";border:1px solid #575853;padding:4px}
        QPushButton:hover,QComboBox:hover {border:2px solid #ffbd26}
        QPushButton#open {background:#ffbd26;color:#121519;border:0}
        QPushButton#open:hover {background:#ffdb76}
        QPushButton:pressed {background:#1744bb}
        QComboBox QAbstractItemView {background:#252a30;color:white;selection-background-color:#1744bb}
        QSlider::groove:horizontal {height:4px;background:#464b52}
        QSlider::sub-page:horizontal {background:#ffbd26}
        QSlider::handle:horizontal {background:#ffbd26;width:12px;margin:-5px 0;border-radius:5px}
        """)
        self.open_btn = QPushButton('+  OPEN PLATE', self)
        self.open_btn.setObjectName('open')
        self.open_btn.clicked.connect(self.choose)
        self.save_btn = QPushButton('SAVE PNG', self)
        self.save_btn.clicked.connect(self.save)
        self.extra = QComboBox(self)
        self.extra.addItems(['More filters'] + names[5:])
        self.extra.activated.connect(
            lambda n: (
                self.apply(n + 4)
                if n
                else self.extra.setCurrentIndex(max(0, self.index - 4))
            )
        )
        self.engine = QComboBox(self)
        self.engine.addItem('LPRNet', 'LPRNet')
        self.engine.addItem('PaddleOCR', 'PaddleOCR')

        self.reading = QComboBox(self)
        self.reading.addItems(['OCR', 'OCR + Preprocess', 'Off'])

        if find_spec('onnxruntime') and (root / 'model/pp4.onnx').is_file():
            self.engine.setCurrentIndex(1)

        self.engine.currentIndexChanged.connect(self.change_engine)
        self.reading.currentIndexChanged.connect(self.change_engine)
        self.engine.setToolTip('Select a recognition model')
        self.reading.setToolTip('Preprocessing affects the two OCR readings only. Saved images stay unchanged.')
        self.last_error = ''
        for key, fn in [('Ctrl+O', self.choose), ('Ctrl+S', self.save)]:
            QShortcut(QKeySequence(key), self, activated=fn)
        for i in range(8):
            QShortcut(
                QKeySequence(str(i + 1)), self, activated=lambda i=i: self.apply(i)
            )
        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.setRange(0, 100)
        self.slider.setValue(100)
        self.slider.setToolTip('0% original   /   100% full filter')
        self.slider.valueChanged.connect(self.mix)
        self.slider.sliderReleased.connect(self.read_output)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.read_output)
        self.hold = QPushButton('Hold original', self)
        self.hold.pressed.connect(lambda: self.compare_with(True))
        self.hold.released.connect(lambda: self.compare_with(False))
        self.cards = self.portraits()
        self.hover = -1
        self.index = 4
        self.focus_x = 4.0
        self.pool = ThreadPoolExecutor(1)
        self.jobs = [None, None]
        self.versions = [0, 0]
        self.words = ['', '']
        self.ready.connect(self.show_reading)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.load(root / 'sample.jpg')

    def portraits(self):
        source = QPixmap(str(root / 'team.png'))
        return [
            source.copy(
                round(i * source.width() / 5),
                0,
                round((i + 1) * source.width() / 5) - round(i * source.width() / 5),
                source.height(),
            )
            for i in range(5)
        ]

    def compare_with(self, active):
        self.compare = active
        self.update()

    def mix(self):
        amount = self.slider.value() / 100
        self.result = cv2.addWeighted(
            self.source, 1 - amount, self.filtered, amount, 0
        )
        self.output = pixmap(self.result)
        self.versions[1] += 1
        self.words[1] = '...'
        self.pending_report = True
        self.delay.start(240)
        self.update()

    def filter_report(self):

        difference = cv2.absdiff(self.source, self.result)
        changed = cv2.countNonZero(difference)
        percentage = 100 * changed / difference.size
        strength = self.slider.value()

        if strength == 0:
            status = 'BYPASSED - original image'
        elif changed == 0:
            status = 'APPLIED - no pixel change'
        else:
            status = 'APPLIED - pixels changed'

        print(f'\n[LPRNET] {self.filename} | {names[self.index]} | Strength {strength}%')
        print('Status:', status)
        print('Identical:', changed == 0)
        print(f'Mean Difference: {difference.mean():.4f}')
        print(f'Max Difference: {difference.max()}')
        print(f'Changed Pixels: {changed}/{difference.size} ({percentage:.2f}%)', flush=True)


    def read_output(self):
        self.delay.stop()

        if self.pending_report:
            self.filter_report()
            self.pending_report = False

        self.request(1, self.result)

    def choose(self):
        file = QFileDialog.getOpenFileName(
            self,
            'Open cropped plate',
            '',
            'Images (*.jpg *.jpeg *.png *.webp *.bmp)',
        )[0]
        if file:
            self.load(file)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.load(e.mimeData().urls()[0].toLocalFile())

    def load(self, file):
        try:
            img = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
            if (
                img is None
                or min(img.shape[:2]) < 12
                or img.shape[0] * img.shape[1] > 4000000
            ):
                raise ValueError()
        except (OSError, ValueError, cv2.error):
            QMessageBox.warning(
                self, 'LPRNET', 'Choose a cropped plate image up to 4 MP.'
            )
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        filtered = self.run_filter(self.index, gray)

        if filtered is None:
            return

        self.source = gray
        self.original = pixmap(self.source)
        self.filename = str(file).replace(chr(92), '/').split('/')[-1]
        self.request(0, self.source)
        self.apply(self.index, filtered)


    def run_filter(self, index, image):

        try:
            output = methods[names[index]](image)

            if output.shape != image.shape or output.dtype != image.dtype:
                raise ValueError('Invalid filter output')

            return output

        except Exception as error:
            message = f'{names[index]} | FAILED | {error}'
            print('[LPRNET]', message, flush=True)
            QMessageBox.warning(self, 'Filter failed', message)
            return None


    def apply(self, index, filtered=None):

        if filtered is None:
            filtered = self.run_filter(index, self.source)

        if filtered is None:
            self.extra.setCurrentIndex(max(0, self.index - 4))
            return


        if self.index >= 5:
            self.focus_x = index
        self.index = index
        self.extra.setCurrentIndex(max(0, index - 4))
        self.filtered = filtered
        self.mix()
        self.read_output()
        self.start = monotonic()
        self.timer.start(16)
        self.update()

    def change_engine(self):

        self.last_error = ''
        self.engine.setEnabled(self.reading.currentText() != 'Off')
        self.refresh()


    def refresh(self):
        self.request(0, self.source)
        self.request(1, self.result)
        self.update()

    def request(self, side, img):
        self.versions[side] += 1
        if self.jobs[side]:
            self.jobs[side].cancel()
        self.words[side] = 'Reading...'
        self.jobs[side] = self.pool.submit(
            self.scan, side, self.versions[side], img,
            self.engine.currentData(), self.reading.currentText()
        )

    def scan(self, side, version, img, engine, mode):
        try:
            text = read_plate(img, engine, mode)
        except Exception as exc:
            print(exc, flush=True)
            text = 'ERROR ' + str(exc)
        self.ready.emit(side, version, text)

    def show_reading(self, side, version, text):
        if self.versions[side] == version:
            if text.startswith('ERROR '):
                message = text[6:]
                text = 'OCR error'
                if self.last_error != message:
                    self.last_error = message
                    QMessageBox.warning(self, 'OCR error', message + '\n\nPython: ' + sys.executable)
            if text == 'OCR off' and not ocr.weights_path.is_file():
                text = 'Choose an OCR engine'
            self.words[side] = text
            self.update()

    def save(self):
        file = QFileDialog.getSaveFileName(
            self, 'Save result', names[self.index] + '.png', 'PNG (*.png)'
        )[0]
        if file:
            try:
                cv2.imencode('.png', self.result)[1].tofile(
                    file if file.lower().endswith('.png') else file + '.png'
                )
            except OSError as exc:
                QMessageBox.warning(self, 'Save failed', str(exc))

    def animate(self):
        for i, v in enumerate(self.fade):
            self.fade[i] = v + (int(i == self.hover) - v) * 0.24
        self.focus_x += (self.index - self.focus_x) * 0.23
        if monotonic() - self.start > 0.65 and all(
            abs(v - int(i == self.hover)) < 0.01 for i, v in enumerate(self.fade)
        ):
            self.focus_x = self.index
            self.timer.stop()
        self.update()

    def resizeEvent(self, e):
        w, h = self.width(), self.height()
        self.open_btn.setGeometry(w - 278, 25, 145, 43)
        self.save_btn.setGeometry(w - 124, 25, 106, 43)
        self.extra.setGeometry(w - 152, h - 43, 134, 32)
        self.engine.setGeometry(16, h - 43, 128, 32)
        self.reading.setGeometry(152, h - 43, 178, 32)
        self.slider.setGeometry(414, h - 42, w - 752, 28)
        self.hold.setGeometry(w - 292, h - 43, 126, 32)
        self.cw = min((w - 36) // 5, int((h - 366) * 0.6))
        self.left = (w - 5 * self.cw) // 2
        self.ch = round(self.cw * 1.66)

    def hit(self, e):
        x, y = e.position().toTuple()
        if self.left <= x < self.left + 5 * self.cw and 104 <= y < 104 + self.ch:
            return int((x - self.left) // self.cw)
        return -1

    def mouseMoveEvent(self, e):
        self.hover = self.hit(e)
        self.timer.start(16)
        self.setCursor(Qt.PointingHandCursor if self.hover >= 0 else Qt.ArrowCursor)
        self.update()

    def leaveEvent(self, e):
        self.hover = -1
        self.timer.start(16)
        self.update()

    def mousePressEvent(self, e):
        i = self.hit(e)
        if i >= 0 and e.button() == Qt.LeftButton:
            self.apply(i)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(ink))
        p.drawPixmap(QRect(18, 13, 66, 66), self.logo)

        label(
            p,
            QRect(97, 3, 170, 74),
            'LPRNET',
            60,
            paper,
            'Bebas Neue',
            Qt.AlignLeft | Qt.AlignVCenter,
        )
        label(
            p,
            QRect(99, 66, 170, 17),
            'PLATE RESTORATION',
            11,
            gold,
            'Montserrat',
            Qt.AlignLeft | Qt.AlignVCenter,
        )

        cx = w // 2 - 9
        label(
            p,
            QRect(cx - 125, 6, 250, 44),
            'النطق بالحكم يوم',
            20,
            paper,
            'Noto Kufi Arabic',
        )
        label(
            p,
            QRect(cx - 125, 45, 250, 44),
            '21 / 12 / 2026',
            35,
            gold,
            'Bebas Neue',
        )

        p.fillRect(18, 94, w - 36, 2, QColor(gold))

        for i, pic in enumerate(self.cards):
            r = QRect(self.left + i * self.cw, 104, self.cw, self.ch)
            p.drawPixmap(r, pic)
            f = self.fade[i]
            if f > 0.01:
                glow = QLinearGradient(0, r.top(), 0, r.bottom())
                glow.setColorAt(0, QColor(255, 237, 183, int(70 * f)))
                glow.setColorAt(0.55, QColor(255, 240, 211, 0))
                glow.setColorAt(1, QColor(255, 190, 45, int(65 * f)))
                p.fillRect(r, glow)
                p.setPen(QPen(QColor(255, 255, 255, int(245 * f)), 3))
                p.drawRect(r.adjusted(2, 2, -2, -2))
        if self.index < 5 and self.focus_x < 5:
            x = self.left + round(self.focus_x * self.cw)
            p.setPen(QPen(QColor(gold), 4))
            p.drawRect(x + 2, 106, self.cw - 4, self.ch - 4)
            p.fillRect(x, 104 + self.ch, self.cw, 4, QColor(gold))
        top = 119 + self.ch
        width = (w - 48) // 2
        for i, pic in enumerate([self.original, self.output]):
            held = i and self.compare
            if held:
                pic = self.original
            x = 18 + i * (width + 12)
            color = paper if not i else gold
            p.fillRect(x, top, width, 30, QColor(color))
            title = (
                '01   /   ORIGINAL'
                if not i
                else 'ORIGINAL' if held else '02   /   ' + names[self.index].upper()
            )
            label(
                p,
                QRect(x + 12, top, width - 24, 30),
                title,
                18,
                ink,
                'Barlow Condensed',
                Qt.AlignLeft | Qt.AlignVCenter,
            )
            detail = (
                self.filename[:19] if not i else f'{pic.width()} x {pic.height()}'
            )
            label(
                p,
                QRect(x, top, width - 12, 30),
                detail,
                11,
                ink,
                'Montserrat',
                Qt.AlignRight | Qt.AlignVCenter,
            )
            area = QRect(x, top + 30, width, h - top - 128)
            p.fillRect(area, QColor('#24282e'))
            size = pic.size().scaled(
                width - 20, area.height() - 14, Qt.KeepAspectRatio
            )
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(area.center())
            p.drawPixmap(target, pic)
            progress = (monotonic() - self.start) / 0.55
            if i and not held and progress < 1:
                sx = target.left() + int(progress * target.width())
                p.fillRect(
                    sx,
                    target.top(),
                    target.right() - sx,
                    target.height(),
                    QColor(0, 0, 0, 110),
                )
                beam = QLinearGradient(sx - 40, 0, sx, 0)
                beam.setColorAt(0, QColor(255, 203, 33, 0))
                beam.setColorAt(1, QColor(255, 203, 33, 92))
                p.fillRect(
                    QRect(sx - 40, target.top(), 40, target.height()).intersected(
                        target
                    ),
                    beam,
                )
                p.fillRect(sx, target.top(), 2, target.height(), QColor(gold))
            p.fillRect(x, h - 98, width, 41, QColor('#30353c'))
            label(
                p,
                QRect(x, h - 98, width, 41),
                self.words[0 if held else i],
                23,
                color,
                self.plate_font,
            )
        label(p, QRect(331, h - 44, 83, 33), 'Strength', 12, paper)
        label(
            p,
            QRect(w - 337, h - 44, 44, 33),
            str(self.slider.value()) + '%',
            12,
            gold,
        )
        p.end()

    def closeEvent(self, e):
        self.pool.shutdown(wait=False, cancel_futures=True)
        e.accept()


if __name__ == '__main__':
    if sys.platform == 'win32':
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            'LPRNET.Desktop'
        )
    app = QApplication(sys.argv)
    window = Lineup()
    window.show()
    sys.exit(app.exec())
