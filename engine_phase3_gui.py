import math
import signal
import sys
import time
import numpy as np
from PyQt5.QtCore import QThread, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from engine_phase1 import TrilaterationEngine, UWBParser
from engine_phase2_nav import AStarPlanner, ShoppingMapEnv

PPM = 40


class UWBHardwareMockThread(QThread):
    pos_signal = pyqtSignal(float, float)

    def __init__(self, anchors):
        super().__init__()
        self.anchors = anchors
        self.parser = UWBParser()
        self.engine = TrilaterationEngine(anchors)
        self.running = True

        self.real_x = 2.0
        self.real_y = 2.0
        self.waypoints = []

    def set_waypoints(self, path):
        self.waypoints = path or []

    def run(self):
        while self.running:
            if self.waypoints:
                tx, ty = self.waypoints[0]
                dx = tx - self.real_x
                dy = ty - self.real_y
                dist = math.hypot(dx, dy)
                if dist > 0.15:
                    self.real_x += (dx / dist) * 0.15
                    self.real_y += (dy / dist) * 0.15
                else:
                    self.waypoints.pop(0)

            dist_str = []
            for ax, ay, az in self.anchors:
                d = math.sqrt((self.real_x - ax) ** 2 + (self.real_y - ay) ** 2 + (1.2 - az) ** 2)
                d += np.random.normal(0, 0.05)
                dist_str.append(f"{int(d * 1000):08x}")

            raw_uwb_str = "mc ff " + " ".join(dist_str) + " 095f c1 a01"
            ranges = self.parser.parse_frame(raw_uwb_str)
            if ranges:
                pos = self.engine.calculate_position(ranges, initial_guess=[self.real_x, self.real_y, 1.2])
                if pos is not None:
                    self.pos_signal.emit(pos[0], pos[1])

            time.sleep(0.1)

    def stop(self):
        self.running = False


class IconHelper:
    @staticmethod
    def create_navigate_icon(size=24, color="#2C3E50"):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        pen = QPen(QColor(color), 2)
        painter.setPen(pen)
        painter.setBrush(QColor(color))

        center = size // 2
        arrow_path = QPainterPath()
        arrow_path.moveTo(center, 4)
        arrow_path.lineTo(center - 6, size - 6)
        arrow_path.lineTo(center, size - 10)
        arrow_path.lineTo(center + 6, size - 6)
        arrow_path.closeSubpath()
        painter.drawPath(arrow_path)

        painter.end()
        return QIcon(pixmap)


class SmartCartNavWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Cart Navigation System")
        self.setMinimumSize(1200, 700)
        self.setStyleSheet(
            """
            QMainWindow { background-color: #FAFAFA; }
            QLabel {
                color: #2C3E50;
                font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
            }
            QLineEdit {
                background-color: #FFFFFF;
                border: 1px solid #E0E0E0;
                border-radius: 8px;
                padding: 10px 12px;
                font-size: 13px;
                color: #2C3E50;
            }
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #E0E0E0;
                border-radius: 8px;
                padding: 12px 16px;
                font-size: 13px;
                color: #2C3E50;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #F5F5F5;
                border-color: #BDBDBD;
            }
            QPushButton:pressed { background-color: #EEEEEE; }
            QPushButton:checked {
                background-color: #2C3E50;
                color: #FFFFFF;
                border-color: #2C3E50;
            }
            QGroupBox {
                font-weight: 600;
                font-size: 14px;
                color: #2C3E50;
                border: none;
                margin-top: 16px;
                padding-top: 16px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 0px;
                padding: 0 8px;
            }
            QGraphicsView {
                border: 1px solid #E0E0E0;
                border-radius: 12px;
                background-color: #FFFFFF;
            }
            QScrollArea {
                border: 1px solid #E0E0E0;
                border-radius: 8px;
                background-color: #FFFFFF;
            }
        """
        )

        self.cart_start = (1.4, 18.7)
        self.checkout_pos = (26.6, 18.7)
        self.cart_coord = self.cart_start
        self.path_item = None
        self.map_labels = []

        self.market = self.setup_market_environment()
        self.planner = AStarPlanner(self.market)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(24)

        left_panel = QVBoxLayout()
        left_panel.setContentsMargins(0, 0, 0, 0)
        left_panel.setSpacing(16)

        header_label = QLabel("导航地图")
        header_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        left_panel.addWidget(header_label)

        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.view.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.view.setAlignment(Qt.AlignCenter)
        left_panel.addWidget(self.view, stretch=1)

        zoom_controls = QHBoxLayout()
        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setFixedSize(48, 48)
        zoom_in_btn.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        zoom_in_btn.clicked.connect(lambda: self.view.scale(1.2, 1.2))

        zoom_out_btn = QPushButton("-")
        zoom_out_btn.setFixedSize(48, 48)
        zoom_out_btn.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        zoom_out_btn.clicked.connect(lambda: self.view.scale(1 / 1.2, 1 / 1.2))

        reset_zoom_btn = QPushButton("R")
        reset_zoom_btn.setFixedSize(48, 48)
        reset_zoom_btn.setFont(QFont("Segoe UI", 14, QFont.Bold))
        reset_zoom_btn.clicked.connect(self.reset_view)

        zoom_controls.addWidget(zoom_in_btn)
        zoom_controls.addWidget(zoom_out_btn)
        zoom_controls.addWidget(reset_zoom_btn)
        zoom_controls.addStretch(1)
        left_panel.addLayout(zoom_controls)

        main_layout.addLayout(left_panel, stretch=3)

        right_panel = QVBoxLayout()
        right_panel.setSpacing(12)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        brand_title = QLabel("Smart Cart")
        brand_title.setFont(QFont("Segoe UI", 20, QFont.Bold))
        self.coord_label = QLabel("X: 2.00 m  |  Y: 2.00 m")
        self.coord_label.setFont(QFont("Segoe UI", 11))
        self.status_indicator = QLabel("● Active")
        self.status_indicator.setStyleSheet("color: #27AE60;")
        top_row.addWidget(brand_title)
        top_row.addWidget(self.coord_label)
        top_row.addStretch(1)
        top_row.addWidget(self.status_indicator)
        right_panel.addLayout(top_row)

        search_group = QGroupBox("搜索商品")
        search_layout = QVBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("输入关键词，例如：水果")
        self.search_input.returnPressed.connect(self.on_search)

        search_btn = QPushButton("搜索并导航")
        search_btn.clicked.connect(self.on_search)

        self.search_result_label = QLabel("")
        self.search_result_label.setStyleSheet("color: #7F8C8D;")

        search_layout.addWidget(self.search_input)
        search_layout.addWidget(search_btn)
        search_layout.addWidget(self.search_result_label)
        search_group.setLayout(search_layout)
        right_panel.addWidget(search_group)

        nav_group = QGroupBox("快速导航")
        nav_group_layout = QVBoxLayout()

        self.nav_scroll = QScrollArea()
        self.nav_scroll.setWidgetResizable(True)
        self.nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_scroll.setMinimumHeight(180)
        self.nav_scroll.setMaximumHeight(260)

        self.nav_scroll_content = QWidget()
        nav_vbox = QVBoxLayout(self.nav_scroll_content)
        nav_vbox.setContentsMargins(8, 8, 8, 8)
        nav_vbox.setSpacing(8)
        self.nav_vbox = nav_vbox
        self.buttons = {}
        icon_helper = IconHelper()
        self.nav_icon_helper = icon_helper
        self.nav_scroll.setWidget(self.nav_scroll_content)
        self.rebuild_nav_buttons()

        nav_group_layout.addWidget(self.nav_scroll)
        nav_group.setLayout(nav_group_layout)
        right_panel.addWidget(nav_group)

        manage_group = QGroupBox("商品管理")
        manage_layout = QVBoxLayout()
        self.manage_name_input = QLineEdit()
        self.manage_name_input.setPlaceholderText("商品名称（必填）")
        self.manage_new_name_input = QLineEdit()
        self.manage_new_name_input.setPlaceholderText("新名称（改名时可填）")
        self.manage_x_input = QLineEdit()
        self.manage_x_input.setPlaceholderText("X 坐标（米）")
        self.manage_y_input = QLineEdit()
        self.manage_y_input.setPlaceholderText("Y 坐标（米）")

        add_btn = QPushButton("添加商品")
        add_btn.clicked.connect(self.on_add_item)
        delete_btn = QPushButton("删除商品")
        delete_btn.clicked.connect(self.on_delete_item)
        update_btn = QPushButton("修改商品")
        update_btn.clicked.connect(self.on_update_item)

        xy_row = QHBoxLayout()
        xy_row.setSpacing(8)
        xy_row.addWidget(self.manage_x_input)
        xy_row.addWidget(self.manage_y_input)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        action_row.addWidget(add_btn)
        action_row.addWidget(update_btn)
        action_row.addWidget(delete_btn)

        manage_layout.addWidget(self.manage_name_input)
        manage_layout.addWidget(self.manage_new_name_input)
        manage_layout.addLayout(xy_row)
        manage_layout.addLayout(action_row)
        manage_group.setLayout(manage_layout)
        right_panel.addWidget(manage_group)
        right_panel.addStretch(1)

        main_layout.addLayout(right_panel, stretch=1)

        self.draw_static_scene()
        self.cart_item = self.scene.addEllipse(-10, -10, 20, 20, QPen(QColor("#E74C3C"), 2), QBrush(QColor("#E74C3C")))

        w_px = self.market.cols * self.market.res * PPM
        h_px = self.market.rows * self.market.res * PPM
        self.view.fitInView(0, 0, w_px, h_px, Qt.KeepAspectRatio)

        map_width_m = self.market.cols * self.market.res
        map_height_m = self.market.rows * self.market.res
        self.anchors_config = [
            [0.0, 0.0, 2.5],
            [map_width_m, 0.0, 2.5],
            [map_width_m, map_height_m, 2.5],
            [0.0, map_height_m, 2.5],
        ]
        self.hw_thread = UWBHardwareMockThread(self.anchors_config)
        self.hw_thread.real_x = self.cart_coord[0]
        self.hw_thread.real_y = self.cart_coord[1]
        self.hw_thread.pos_signal.connect(self.update_cart_ui)
        self.hw_thread.start()
        self._thread_stopped = False

    def setup_market_environment(self):
        market = ShoppingMapEnv(width_m=28.0, height_m=20.0, resolution=0.5)
        self.map_labels = []

        def add_zone(x_min, y_min, x_max, y_max, label, poi=None):
            market.add_shelf_obstacle(x_min, y_min, x_max, y_max, inflation_m=0.0)
            self.map_labels.append((label, x_min, y_min, x_max, y_max))
            if poi is None:
                cx = (x_min + x_max) / 2.0
                cy = (y_min + y_max) / 2.0
                market.add_poi(label, cx, cy)
            else:
                market.add_poi(poi[0], poi[1], poi[2])

        # 顶部区域：生活用品 + 调味品
        add_zone(0.5, 0.5, 9.0, 2.0, "生活用品")
        add_zone(9.6, 0.5, 12.8, 2.1, "香油")
        add_zone(12.8, 0.5, 16.0, 2.1, "酱油")
        add_zone(16.0, 0.5, 19.2, 2.1, "辣椒酱")
        add_zone(19.2, 0.5, 22.4, 2.1, "醋")
        add_zone(22.4, 0.5, 25.6, 2.1, "生抽")

        # 左侧纸巾
        add_zone(0.6, 4.0, 1.4, 6.8, "纸巾A", poi=("纸巾", 1.0, 5.4))
        add_zone(0.6, 6.8, 1.4, 9.6, "纸巾B")

        # 左中日化
        add_zone(2.8, 5.6, 5.5, 6.6, "洗面奶")
        add_zone(5.5, 5.6, 8.2, 6.6, "肥皂")
        add_zone(2.8, 6.6, 5.5, 7.6, "浴巾")
        add_zone(5.5, 6.6, 8.2, 7.6, "毛巾")
        add_zone(2.8, 8.5, 5.5, 9.5, "牙刷")
        add_zone(5.5, 8.5, 8.2, 9.5, "牙膏")
        add_zone(2.8, 9.5, 5.5, 10.5, "沐浴露")
        add_zone(5.5, 9.5, 8.2, 10.5, "洗发水")

        # 中间货架：米面杂粮
        add_zone(9.8, 3.7, 12.5, 4.7, "大米")
        add_zone(12.5, 3.7, 15.2, 4.7, "小米")
        add_zone(15.2, 3.7, 17.9, 4.7, "黑米")
        add_zone(17.9, 3.7, 20.6, 4.7, "薏米")
        add_zone(20.6, 3.7, 23.3, 4.7, "黑豆")
        add_zone(9.8, 4.7, 12.5, 5.7, "冷藏丸子")
        add_zone(12.5, 4.7, 15.2, 5.7, "冰糖")
        add_zone(15.2, 4.7, 17.9, 5.7, "面粉")
        add_zone(17.9, 4.7, 20.6, 5.7, "大豆")
        add_zone(20.6, 4.7, 23.3, 5.7, "红豆")

        # 水果区
        add_zone(9.8, 7.3, 12.5, 8.3, "苹果")
        add_zone(12.5, 7.3, 15.2, 8.3, "橘子")
        add_zone(15.2, 7.3, 17.9, 8.3, "橙子")
        add_zone(17.9, 7.3, 20.6, 8.3, "桃子")
        add_zone(20.6, 7.3, 23.3, 8.3, "西瓜")
        add_zone(9.8, 8.3, 12.5, 9.3, "香蕉")
        add_zone(12.5, 8.3, 15.2, 9.3, "柚子")
        add_zone(15.2, 8.3, 17.9, 9.3, "火龙果")
        add_zone(17.9, 8.3, 20.6, 9.3, "菠萝")
        add_zone(20.6, 8.3, 23.3, 9.3, "哈密瓜")

        # 蔬菜区
        add_zone(9.8, 10.9, 12.5, 11.9, "芹菜")
        add_zone(12.5, 10.9, 15.2, 11.9, "白菜")
        add_zone(15.2, 10.9, 17.9, 11.9, "菠菜")
        add_zone(17.9, 10.9, 20.6, 11.9, "香菜")
        add_zone(20.6, 10.9, 23.3, 11.9, "韭菜")
        add_zone(9.8, 11.9, 12.5, 12.9, "土豆")
        add_zone(12.5, 11.9, 15.2, 12.9, "芥菜")
        add_zone(15.2, 11.9, 17.9, 12.9, "茄子")
        add_zone(17.9, 11.9, 20.6, 12.9, "西葫芦")
        add_zone(20.6, 11.9, 23.3, 12.9, "蒜苔")

        # 中下黑框区
        add_zone(4.3, 13.2, 6.7, 16.4, "箱装礼品")
        add_zone(9.5, 14.2, 12.0, 16.8, "面包")
        add_zone(12.4, 14.2, 14.9, 16.8, "饼干")
        add_zone(15.3, 14.2, 17.8, 16.8, "牛奶")

        # 右侧竖排
        add_zone(26.0, 2.8, 27.0, 5.4, "猪肉")
        add_zone(26.0, 5.4, 27.0, 8.0, "鸡肉")
        add_zone(26.0, 8.0, 27.0, 10.6, "牛肉")
        add_zone(26.0, 11.8, 27.0, 14.4, "饮料")
        add_zone(26.0, 14.4, 27.0, 17.0, "酒水")

        # 底部关键位置（可导航 POI，不设障碍）
        market.add_poi("购物车起点", self.cart_start[0], self.cart_start[1])
        market.add_poi("收费站", self.checkout_pos[0], self.checkout_pos[1])
        return market

    def draw_static_scene(self):
        w_px = self.market.cols * self.market.res * PPM
        h_px = self.market.rows * self.market.res * PPM
        self.scene.addRect(0, 0, w_px, h_px, QPen(Qt.NoPen), QBrush(QColor("#FAFAFA")))

        for r in range(self.market.rows):
            for c in range(self.market.cols):
                x, y = c * self.market.res, r * self.market.res
                cell_val = self.market.grid[r, c]
                if cell_val == 2:
                    self.scene.addRect(
                        x * PPM,
                        y * PPM,
                        self.market.res * PPM,
                        self.market.res * PPM,
                        QPen(Qt.NoPen),
                        QBrush(QColor("#DDE3EA")),
                    )
                elif cell_val == 1:
                    self.scene.addRect(
                        x * PPM,
                        y * PPM,
                        self.market.res * PPM,
                        self.market.res * PPM,
                        QPen(Qt.NoPen),
                        QBrush(QColor("#EEF2F5")),
                    )

        poi_icon_size = 10
        hidden_position_markers = {"购物车起点", "收费站"}
        for name, (px_m, py_m) in self.market.poi_db.items():
            if name in hidden_position_markers:
                continue
            self.scene.addEllipse(
                px_m * PPM - poi_icon_size // 2,
                py_m * PPM - poi_icon_size // 2,
                poi_icon_size,
                poi_icon_size,
                QPen(QColor("#8FBE95"), 2),
                QBrush(QColor("#E8F6EA")),
            )

        self._draw_special_markers()

        # 货架标签（避免与 POI 文本重叠，直接画在货架中心）
        for label, x_min, y_min, x_max, y_max in self.map_labels:
            center_x = ((x_min + x_max) / 2.0) * PPM
            center_y = ((y_min + y_max) / 2.0) * PPM
            text_item = self.scene.addText(label)
            text_item.setDefaultTextColor(QColor("#111111"))
            text_item.setFont(QFont("Microsoft YaHei", 9, QFont.Medium))
            br = text_item.boundingRect()
            text_item.setPos(center_x - br.width() / 2.0, center_y - br.height() / 2.0)

    def _draw_special_markers(self):
        # 左下角购物车起点符号（放大）
        cart_x = self.cart_start[0] * PPM
        cart_y = self.cart_start[1] * PPM
        self.scene.addRect(
            cart_x - 15,
            cart_y - 14,
            30,
            18,
            QPen(QColor("#2C3E50"), 2),
            QBrush(QColor("#FFFFFF")),
        )
        self.scene.addEllipse(cart_x - 12, cart_y + 5, 8, 8, QPen(QColor("#2C3E50"), 2), QBrush(QColor("#2C3E50")))
        self.scene.addEllipse(cart_x + 4, cart_y + 5, 8, 8, QPen(QColor("#2C3E50"), 2), QBrush(QColor("#2C3E50")))
        cart_text = self.scene.addText("购物车起点")
        cart_text.setDefaultTextColor(QColor("#2C3E50"))
        cart_text.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        cart_br = cart_text.boundingRect()
        cart_text.setPos(cart_x - cart_br.width() / 2.0, cart_y + 20)

        # 右下角收费站符号（放大）
        checkout_x = self.checkout_pos[0] * PPM
        checkout_y = self.checkout_pos[1] * PPM
        self.scene.addEllipse(
            checkout_x - 17,
            checkout_y - 17,
            34,
            34,
            QPen(QColor("#1F6FEB"), 2),
            QBrush(QColor("#EAF2FF")),
        )
        fee_text = self.scene.addText("￥")
        fee_text.setDefaultTextColor(QColor("#1F6FEB"))
        fee_text.setFont(QFont("Microsoft YaHei", 17, QFont.Bold))
        br = fee_text.boundingRect()
        fee_text.setPos(checkout_x - br.width() / 2.0, checkout_y - br.height() / 2.0)
        checkout_text = self.scene.addText("收费站")
        checkout_text.setDefaultTextColor(QColor("#1F6FEB"))
        checkout_text.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        checkout_br = checkout_text.boundingRect()
        checkout_text.setPos(checkout_x - checkout_br.width() / 2.0, checkout_y + 24)

    def on_navigate_clicked(self, item_name):
        if item_name not in self.market.poi_db:
            self.search_result_label.setText(f"商品不存在：{item_name}")
            return
        target_pos = self.market.poi_db[item_name]
        path_m = self.planner.plan(self.cart_coord, target_pos)

        for btn in self.buttons.values():
            btn.setChecked(False)
        self.buttons[item_name].setChecked(True)

        if path_m:
            if self.path_item:
                self.scene.removeItem(self.path_item)

            qpath = QPainterPath()
            qpath.moveTo(path_m[0][0] * PPM, path_m[0][1] * PPM)
            for x, y in path_m[1:]:
                qpath.lineTo(x * PPM, y * PPM)

            path_pen = QPen(QColor("#3498DB"), 3, Qt.SolidLine)
            path_pen.setCapStyle(Qt.RoundCap)
            path_pen.setJoinStyle(Qt.RoundJoin)
            self.path_item = self.scene.addPath(qpath, path_pen)

            self.hw_thread.set_waypoints(path_m.copy())
            self.search_result_label.setText(f"已规划到：{item_name}")
        else:
            self.search_result_label.setText(f"无法找到通往 {item_name} 的路线")

    def on_search(self):
        search_text = self.search_input.text().strip()
        if not search_text:
            self.search_result_label.setText("请输入商品名称")
            return

        found_items = [item for item in self.market.poi_db.keys() if search_text.lower() in item.lower()]

        if len(found_items) == 0:
            self.search_result_label.setText(f"未找到包含 \"{search_text}\" 的商品")
        elif len(found_items) == 1:
            self.on_navigate_clicked(found_items[0])
            self.search_input.clear()
        else:
            self.search_result_label.setText(f"找到 {len(found_items)} 个商品：{', '.join(found_items[:3])}")

    def update_cart_ui(self, x, y):
        self.cart_coord = (x, y)
        self.coord_label.setText(f"X: {x:.2f} m  |  Y: {y:.2f} m")
        self.cart_item.setPos(x * PPM, y * PPM)

    def rebuild_nav_buttons(self):
        while self.nav_vbox.count():
            item = self.nav_vbox.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.buttons = {}
        ordered_names = list(self.market.poi_db.keys())
        pinned_top = ["购物车起点", "收费站"]
        for pinned in reversed(pinned_top):
            if pinned in ordered_names:
                ordered_names.remove(pinned)
                ordered_names.insert(0, pinned)

        for item_name in ordered_names:
            btn = QPushButton(f"  {item_name}")
            btn.setIcon(self.nav_icon_helper.create_navigate_icon(size=20))
            btn.setIconSize(QSize(20, 20))
            btn.setMinimumHeight(52)
            btn.clicked.connect(lambda _, name=item_name: self.on_navigate_clicked(name))
            self.nav_vbox.addWidget(btn)
            self.buttons[item_name] = btn
        self.nav_vbox.addStretch(1)

    def refresh_map_and_nav(self):
        self.scene.clear()
        self.path_item = None
        self.draw_static_scene()
        self.cart_item = self.scene.addEllipse(
            -10, -10, 20, 20, QPen(QColor("#E74C3C"), 2), QBrush(QColor("#E74C3C"))
        )
        self.cart_item.setPos(self.cart_coord[0] * PPM, self.cart_coord[1] * PPM)
        self.rebuild_nav_buttons()
        self.hw_thread.set_waypoints([])

    def _parse_xy(self, x_text, y_text):
        try:
            x = float(x_text)
            y = float(y_text)
        except ValueError:
            return None
        if x < 0 or y < 0 or x > self.market.cols * self.market.res or y > self.market.rows * self.market.res:
            return None
        r, c = self.market.m2g(x, y)
        if not self.market.is_valid_grid(r, c):
            return None
        return x, y

    def on_add_item(self):
        name = self.manage_name_input.text().strip()
        if not name:
            self.search_result_label.setText("添加失败：请填写商品名称")
            return
        if name in self.market.poi_db:
            self.search_result_label.setText(f"添加失败：{name} 已存在")
            return
        point = self._parse_xy(self.manage_x_input.text().strip(), self.manage_y_input.text().strip())
        if point is None:
            self.search_result_label.setText("添加失败：坐标无效或落在障碍区")
            return

        self.market.add_poi(name, point[0], point[1])
        self.refresh_map_and_nav()
        self.search_result_label.setText(f"已添加商品：{name} ({point[0]:.2f}, {point[1]:.2f})")

    def on_delete_item(self):
        name = self.manage_name_input.text().strip()
        if not name:
            self.search_result_label.setText("删除失败：请填写商品名称")
            return
        if name not in self.market.poi_db:
            self.search_result_label.setText(f"删除失败：不存在商品 {name}")
            return

        del self.market.poi_db[name]
        self.refresh_map_and_nav()
        self.search_result_label.setText(f"已删除商品：{name}")

    def on_update_item(self):
        name = self.manage_name_input.text().strip()
        new_name = self.manage_new_name_input.text().strip()
        if not name:
            self.search_result_label.setText("修改失败：请填写商品名称")
            return
        if name not in self.market.poi_db:
            self.search_result_label.setText(f"修改失败：不存在商品 {name}")
            return
        if new_name and new_name != name and new_name in self.market.poi_db:
            self.search_result_label.setText(f"修改失败：新名称 {new_name} 已存在")
            return

        old_x, old_y = self.market.poi_db[name]
        x_text = self.manage_x_input.text().strip()
        y_text = self.manage_y_input.text().strip()
        if x_text or y_text:
            point = self._parse_xy(x_text, y_text)
            if point is None:
                self.search_result_label.setText("修改失败：坐标无效或落在障碍区")
                return
            old_x, old_y = point

        target_name = new_name if new_name else name
        if target_name != name:
            del self.market.poi_db[name]
        self.market.poi_db[target_name] = (old_x, old_y)
        self.refresh_map_and_nav()
        self.search_result_label.setText(f"已修改商品：{target_name} ({old_x:.2f}, {old_y:.2f})")

    def reset_view(self):
        self.view.resetTransform()

    def closeEvent(self, event):
        self._stop_hw_thread_once()
        super().closeEvent(event)

    def _stop_hw_thread_once(self):
        if self._thread_stopped:
            return
        self._thread_stopped = True
        if self.hw_thread.isRunning():
            self.hw_thread.stop()
            self.hw_thread.wait(2000)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = SmartCartNavWindow()
    window.show()

    # 让终端 Ctrl+C 走窗口关闭流程，确保线程先被优雅停止。
    signal.signal(signal.SIGINT, lambda *_: window.close())
    sigint_timer = QTimer(app)
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)
    app.aboutToQuit.connect(window._stop_hw_thread_once)
    app.aboutToQuit.connect(sigint_timer.stop)

    sys.exit(app.exec_())



