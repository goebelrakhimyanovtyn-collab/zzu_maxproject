import serial
import re
import numpy as np
from scipy.optimize import least_squares
import threading
import time

class UWBParser:
    def __init__(self):
        pass

    def parse_frame(self, frame_line):
        """
        解析 C++ 版本中相同格式的原始 UWB 报文
        报文样例 (4个基站): mc ff 00001388 00001F40 00001F40 00001388 095f c1 00024c24 a01:0 1a9a
        十六进制的距离数据：00001388(HEX) = 5000(mm) = 5(m)
        """
        try:
            line = frame_line.strip()
            # 兼容原项目的 m 或者 mc 报文头
            if not line.startswith('m'):
                return None
            
            parts = line.split()
            # 对应串口输出的前两个分别是 type 和 alarm，之后 4 到 8 个区块是 range 测距。
            ranges = []
            
            # 以下简单截取报文中的前四个测距数据区段进行解析 (为了兼容性假设目前使用4基站布置)
            for p in parts[2:6]: 
                p_lower = p.lower()
                # 根据 C++ 逻辑，f 满值代表这个基站可能被遮挡或者没回传信号
                if p_lower == 'ffffffff' or p_lower == 'ffff':
                    ranges.append(-1.0)
                else:
                    try:
                        r_mm = int(p, 16)
                        ranges.append(r_mm / 1000.0) # 转换为物理米 (meters)
                    except ValueError:
                        ranges.append(-1.0)
            
            return ranges
        except Exception as e:
            print(f"报文解析异常: {e}")
            return None


class TrilaterationEngine:
    def __init__(self, anchors_config, tag_height=1.2, filter_alpha=0.3):
        """
        anchors_config: 包含所有 Anchor (基于真实场地坐标系) 的位置矩阵
        tag_height: 购物车标签固定高度（降维提升稳定性）
        filter_alpha: 低通滤波系数 (0~1, 越小越平滑但会有延迟)
        """
        self.anchors = np.array(anchors_config)
        self.tag_height = tag_height
        self.filter_alpha = filter_alpha
        self.last_pos = None  # 用于记录上一帧位置
    
    def calculate_position(self, ranges, initial_guess=None):
        """
        使用降维(2D)最小二乘法进行坐标解算，并加入低通位置滤波
        """
        valid_anchors = []
        valid_ranges = []
        
        for i, r in enumerate(ranges):
            if r > 0 and i < len(self.anchors):
                valid_anchors.append(self.anchors[i])
                valid_ranges.append(r)
                
        if len(valid_anchors) < 3:
            return None 

        valid_anchors = np.array(valid_anchors)
        valid_ranges = np.array(valid_ranges)

        # 动态选取初始值，极大加速收敛
        if self.last_pos is not None:
            guess_xy = self.last_pos[:2]
        else:
            guess_xy = initial_guess[:2] if initial_guess and len(initial_guess) >= 2 else [0.0, 0.0]

        def error_function(tag_xy):
            # 降维：将 Z 轴强制固定为 tag_height，仅搜索 X, Y 以提高计算稳定和速度
            tag_coord = np.array([tag_xy[0], tag_xy[1], self.tag_height])
            return np.linalg.norm(valid_anchors - tag_coord, axis=1) - valid_ranges

        res = least_squares(error_function, guess_xy)
        raw_x, raw_y = res.x

        # 运动学平滑：加入指数移动平均 (EMA) 低通滤波
        if self.last_pos is None:
            filtered_x, filtered_y = raw_x, raw_y
        else:
            filtered_x = self.filter_alpha * raw_x + (1 - self.filter_alpha) * self.last_pos[0]
            filtered_y = self.filter_alpha * raw_y + (1 - self.filter_alpha) * self.last_pos[1]

        self.last_pos = [filtered_x, filtered_y, self.tag_height]
        return self.last_pos


def serial_reader_mock(engine, parser):
    """
    模拟实时串口读取数据的场景
    """
    print("启动模拟实时测距分析系统...")
    
    # 这是你在商场真实测出的几行报文的假想数据
    mock_frames = [
        "mc ff 00001388 00001388 00001F40 00001F40 095f c1 00024c24 a01:0 1a9a",
        "mc ff 0000138A 0000138A ffffffff 00001F42 095f c1 00024c24 a01:0 1a9b", # 模拟第三个基站信号丢包
        "mc ff 00001770 00001770 00001770 00001770 095f c1 00024c24 a01:0 1a9c",
    ]

    for frame in mock_frames:
        time.sleep(1) # 1Hz的扫描频率
        print("-" * 50)
        print(f"原始报文: {frame}")
        
        ranges = parser.parse_frame(frame)
        print(f"解析到距离 (m): {ranges}")
        
        if ranges:
            # 传入上一帧的大概位置作为初值迭代，可以极大加速寻找过程
            pos = engine.calculate_position(ranges, initial_guess=[5.0, 5.0, 1.0])
            if pos is not None:
                print(f"=> 解析出的 Tag(购物车) 坐标位置: X={pos[0]:.3f}, Y={pos[1]:.3f}, Z={pos[2]:.3f}")
            else:
                print("=> 警告: 有效基站数目太少，无法计算有效坐标。")

if __name__ == "__main__":
    # 配置你的商业实验场地上的 4 个 Anchor 地理位置 (x, y, z)
    # 例如：场馆长10米，宽10米，天花板高2.5米
    anchor_positions = [
        [0.0, 0.0, 2.5],   # A0
        [10.0, 0.0, 2.5],  # A1
        [10.0, 10.0, 2.5], # A2
        [0.0, 10.0, 2.5]   # A3
    ]
    
    # 实例化核心引擎
    engine = TrilaterationEngine(anchor_positions)
    parser = UWBParser()
    
    # 跑个模拟
    serial_reader_mock(engine, parser)
    
    '''
    # 接下来是真正部署时用来对接的代码，暂时注释掉：

    ser = serial.Serial('COM3', 115200, timeout=1)  # 在树莓派上这里可能是 /dev/ttyUSB0
    while True:
        line_data = ser.readline().decode('utf-8', errors='ignore')
        if line_data:
            ranges = parser.parse_frame(line_data)
            if ranges:
                pos = engine.calculate_position(ranges)
                if pos is not None:
                    print(f"REAL-TIME CART POS: X={pos[0]:.2f}, Y={pos[1]:.2f}")
    '''

