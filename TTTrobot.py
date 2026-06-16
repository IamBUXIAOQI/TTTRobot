"""
井字棋机器人上位机
说明：基于 相机模型学习实战改造 2026.5.23
功能：相机标定、棋盘标定、末端追踪、棋盘识别、视觉伺服、AI决策、串口控制
具体说明见md
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import time
import os
import pickle
import json
from enum import Enum, auto
import cv2
import numpy as np
from PIL import Image, ImageTk
import serial
import serial.tools.list_ports
import pygame

# ====================================================================
#                  第一部分：全局配置（统一参数定义）
# ====================================================================

class Config:
    """统一配置类 —— 集中管理所有硬件参数、视觉参数和控制参数。
    
    所有模块通过类属性直接访问，无需实例化。通过修改此类的属性值，
    即可统一调整整个系统的行为参数。
    """

    # ======================== 相机参数 ========================
    CAMERA_INDEX = 0                                # USB相机设备索引（0=第一个摄像头）
    FRAME_WIDTH = 1280                              # 采集帧宽度（像素），影响识别精度和计算量
    FRAME_HEIGHT = 720                              # 采集帧高度（像素）
    CAMERA_FPS = 30                                 # 相机采集帧率，视觉处理需于此匹配

    # ======================== 标定文件路径 ========================
    CAMERA_CALIB_PATH = "camera_calib_params.npz"  # OpenCV相机内参/畸变参数（npz格式）
    BOARD_CALIB_PATH = "board_grid_calib.pkl"      # 棋盘网格+零点标定数据（pickle格式）
    GRID_CENTERS_PATH = "grid_centers.txt"         # 九宫格中心世界坐标（文本格式，便于查看）
    SYSTEM_INIT_PATH = "system_init_state.pkl"     # 综合初始化状态快照（含零点、网格、相机高度）
    HSV_CONFIG_PATH = "hsv_params.json"            # HSV颜色阈值参数（JSON格式，可手动编辑）

    # ======================== 棋盘格标定参数 ========================
    CHESSBOARD_CORNER_SIZE = (8, 5)                # 标定板内角点数（列×行），OpenCV findChessboardCorners使用
    SQUARE_SIZE_MM = 27 * 27                       # 单个棋盘格尺寸（mm²），用于世界坐标计算
    MIN_CALIB_IMAGES = 15                          # 相机标定至少需要采集的有效图像张数

    # ======================== 三个蓝色标定点世界坐标 ========================
    # 用于建立图像像素坐标系→世界坐标系的仿射变换
    # 三个蓝色圆片放置位置（以原点O为基准）:
    #   [0]: 原点O (0, 0)
    #   [1]: X轴正方向点 (140, 0)  —— 距离原点140mm
    #   [2]: Y轴正方向点 (0, 95)   —— 距离原点95mm
    WORLD_POINTS = np.float32([
        [0, 0],
        [140, 0],
        [0, 95]
    ])

    # ======================== 圆片检测参数 ========================
    MIN_AREA = 50                                  # 最小轮廓面积（像素²），过滤噪点
    MAX_AREA = 10000                               # 最大轮廓面积（像素²），排除大块干扰物
    MIN_CIRCULARITY = 0.7                          # 最小圆度（0~1），1为完美圆形，用于区分圆形棋子与杂物

    # ======================== 棋盘识别稳定性 ========================
    STABLE_FRAMES = 30                             # 连续稳定帧数：棋盘状态需连续N帧不变才视为有效识别

    # ======================== 串口通信参数 ========================
    BAUD_RATE_LIST = [9600, 19200, 38400, 57600, 115200]  # 可选波特率列表
    DEFAULT_BAUD = 115200                                 # 默认使用115200bps（高速通信）
    SERIAL_TIMEOUT = 0.1                                  # 串口读取超时（秒），避免阻塞主循环

    # ======================== 速度控制参数 ========================
    # 控制器通过发送速度值（0~MAX_SPEED）到串口来控制步进电机转速
    MAX_SPEED = 1000                     # 最大速度值（无量纲，对应电机最高转速）
    DEFAULT_SPEED = 900                  # 常规移动速度（90% 最大速度）
    LOW_SPEED = 400                      # 靠近目标时的降速值（40%），防止过冲
    APPROACH_DISTANCE = 5.0             # 降速触发距离（mm）：末端距目标小于此值时切换为低速
    STOP_TOLERANCE = 1.0                 # 到位判定误差（mm）：距离目标小于此值视为已到达
    CONTROL_FREQ = 5.0                   # 视觉伺服控制频率（Hz），过高会增加串口通信负担
    CONTROL_PERIOD = 1.0 / CONTROL_FREQ  # 控制循环周期（秒）= 200ms/次

    # ======================== 视差校正参数 ========================
    # 原理：相机光轴近似垂直向下。红色末端圆片高于棋盘平面，
    #       透视导致其在图像上的投影位置与实际棋盘上的投影位置存在偏移。
    #       校正公式（小孔成像）: w_true = w_measured * (H-h)/H + w_center * h/H
    CAMERA_HEIGHT_MM = 500.0             # 相机镜头距棋盘平面的垂直高度（mm），作为自动计算的回退默认值
    END_EFFECTOR_HEIGHT_MM = 80.0       # 末端红色圆片距棋盘平面的高度（mm），用于视差校正
    END_EFFECTOR_OFFSET_X = -63.5        # 红色圆片中心→末端执行器实际位置的X方向固定偏置（mm）
    END_EFFECTOR_OFFSET_Y = 56.7        # 红色圆片中心→末端执行器实际位置的Y方向固定偏置（mm）

    # ======================== 统一HSV颜色阈值参数 ========================
    # 格式: np.array([H_min, S_min, V_min]) / [H_max, S_max, V_max]
    # H(色调): 0~179（OpenCV中H通道范围）, S(饱和度): 0~255, V(明度): 0~255
    # 红色因跨越0°边界，需要用两个范围分别检测低H和高H区域
    HSV = {
        # 蓝色（标定点：三个蓝色圆片，用于建立世界坐标系）
        "blue_lower":  np.array([29, 64, 50]),
        "blue_upper":  np.array([155, 226, 255]),

        # 红色（末端执行器：机器人运动机构末端粘贴的红色圆片）
        "red_lower1":  np.array([0, 100, 50]),      # 红色低H范围 (0°~10°)
        "red_upper1":  np.array([10, 255, 255]),
        "red_lower2":  np.array([160, 100, 50]),    # 红色高H范围 (160°~179°)
        "red_upper2":  np.array([179, 255, 255]),

        # 绿色（棋子颜色A：玩家一方使用的棋子颜色）
        "green_lower": np.array([40, 50, 50]),
        "green_upper": np.array([80, 255, 255]),

        # 紫色（棋子颜色B：机器人/另一方使用的棋子颜色）
        "purple_lower": np.array([125, 50, 50]),
        "purple_upper": np.array([165, 255, 255]),
    }

    @staticmethod
    def save_hsv(filepath=None):
        """将当前Config.HSV参数持久化到JSON文件。
        
        处理numpy数组→Python列表的转换，确保JSON可序列化。
        
        Args:
            filepath: 保存路径，默认为 Config.HSV_CONFIG_PATH
        """
        fp = filepath or Config.HSV_CONFIG_PATH
        data = {}
        for k, v in Config.HSV.items():
            if isinstance(v, np.ndarray):
                data[k] = v.tolist()  # numpy数组→Python列表
            elif isinstance(v, list):
                data[k] = [x.tolist() for x in v]  # 嵌套列表（红色双范围）
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)  # indent=2 使文件人类可读

    @staticmethod
    def load_hsv(filepath=None):
        """从JSON文件加载HSV参数到Config.HSV。
        
        处理Python列表→numpy数组的反向转换。
        
        Args:
            filepath: 加载路径，默认为 Config.HSV_CONFIG_PATH
        
        Returns:
            bool: 加载成功返回True，文件不存在返回False
        """
        fp = filepath or Config.HSV_CONFIG_PATH
        if not os.path.exists(fp):
            return False
        with open(fp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for k, v in data.items():
            if k in Config.HSV:
                existing = Config.HSV[k]
                if isinstance(existing, np.ndarray):
                    Config.HSV[k] = np.array(v)  # 列表→numpy数组
                elif isinstance(existing, list):
                    Config.HSV[k] = [np.array(x) for x in v]  # 嵌套列表还原
        return True

    # ======================== AI棋子编码映射 ========================
    # 机器人执子颜色: 1=紫色, 2=绿色
    # 用户执子颜色: 与机器人相反
    # 棋盘状态编码:    1=紫色棋子, 2=绿色棋子, 0=空格

    # ======================== UI配色方案 ========================
    UI_COLORS = {
        "camera": "#e3f2fd",   # 相机区域背景色（浅蓝）
        "board": "#fff3e0",    # 棋盘区域背景色（浅橙）
        "robot": "#e8f5e9",    # 机器人控制区背景色（浅绿）
        "serial": "#fce4ec",   # 串口区域背景色（浅粉）
        "log": "#f3e5f5",      # 日志区域背景色（浅紫）
        "bg": "#f0f2f5",       # 全局背景色（浅灰蓝）
    }


# ====================================================================
#                  第二部分：有限状态机定义
# ====================================================================

class FSMState(Enum):
    """有限状态机（Finite State Machine）状态枚举。
    
    定义了机器人系统在运行过程中的所有可能状态。
    状态转移由 TTTrobotApp._fsm_loop() 主循环统一管理。
    
    状态流转路径（典型流程）:
        IDLE → CONFIGURED → HOME → BOARD_SCAN → AI_CALCULATE
        → PICK_PIECE → PLACE_PIECE → HOME → WAIT_USER → (循环)
        → GAME_OVER → IDLE
    """
    IDLE = auto()              # 空闲状态：系统启动后或停止后的默认状态
    INIT_CAMERA = auto()       # 初始化阶段1：执行相机内参标定（采集棋盘格图像）
    INIT_BOARD = auto()        # 初始化阶段2：执行棋盘网格标定 + 零点标定
    INIT_ZERO = auto()         # 初始化阶段3：零点位置确认（已整合到INIT_BOARD中）
    INIT_COMPLETE = auto()     # 初始化完成标记：相机+棋盘+零点全部标定完毕
    CONFIGURED = auto()        # 参数已配置：系统已就绪，等待用户点击"启动"
    RUNNING = auto()           # 运行中：FSM主循环正在执行（通用运行态）
    HOME = auto()              # 回零中：机器人末端正在移动到标定的零点位置
    BOARD_SCAN = auto()        # 棋盘识别：相机切换到board模式，分析棋盘上棋子布局
    AI_CALCULATE = auto()      # AI计算：根据当前棋盘状态，调用AI决策引擎选择落子位置
    END_TRACK = auto()         # 末端追踪：相机切换到end模式，实时追踪红色末端位置
    PICK_PIECE = auto()        # 捡起棋子：移动末端到棋盘外己方棋子位置，启动吸盘吸取
    PLACE_PIECE = auto()       # 放下棋子：移动末端到AI决策的目标棋盘格，关闭吸盘放置
    WAIT_USER = auto()         # 等待用户落子：监控棋盘变化，检测用户操作是否合规
    GAME_OVER = auto()         # 游戏结束：任一方获胜或棋盘已满平局
    PAUSED = auto()            # 暂停：违规操作触发或等待棋盘外棋子补充
    ERROR = auto()             # 错误：FSM主循环发生异常，系统自动停机保护


class RobotMode(Enum):
    """机器人运行模式 —— 决定机器人执先手还是后手。
    
    先手(FIRST_HAND): 机器人先落子，然后交替
    后手(SECOND_HAND): 用户先落子，机器人响应
    """
    FIRST_HAND = auto()   # 先手模式：机器人首先落子，执子颜色由UI选择
    SECOND_HAND = auto()  # 后手模式：等待用户先落子，机器人随后响应


# ====================================================================
#                  第三部分：AI核心逻辑
# ====================================================================

class TicTacToeAI:
    """井字棋AI决策引擎 —— 基于贪心评分算法，支持三种难度等级。
    
    棋盘编码:
        0 = 空格
        1 = 紫色棋子（默认机器人方）
        2 = 绿色棋子（默认用户方）
    
    决策原理:
        对每个空位模拟落子后计算综合评分，选择最高分位置。
        评分因素: 直接获胜(100分) > 阻挡对手获胜(90分) > 
                  创建叉子/两条胜线(50分) > 阻挡对手叉子(30分) > 
                  位置优度(中心10分、角落5分、边2分)
    """

    def __init__(self):
        self.difficulty = "hard"  # AI难度: "beginner" / "easy" / "hard"

    # ==================== 基础工具函数 ====================
    @staticmethod
    def check_winner(board, player):
        """检查指定玩家是否获胜。
        
        遍历所有行、列、两条对角线，检查是否存在三连。
        
        Args:
            board: 3x3矩阵，值为0/1/2
            player: 要检查的玩家编号（1或2）
        
        Returns:
            bool: player是否在任意行/列/对角线上连成三子
        """
        # 检查三行
        for i in range(3):
            if all(board[i][j] == player for j in range(3)):
                return True
            if all(board[j][i] == player for j in range(3)):
                return True
        # 检查两条对角线
        if board[0][0] == board[1][1] == board[2][2] == player:
            return True
        if board[0][2] == board[1][1] == board[2][0] == player:
            return True
        return False

    @staticmethod
    def is_board_full(board):
        """判断棋盘是否已满（所有9格均有棋子）。
        
        Returns:
            bool: 棋盘无空位返回True（平局判定用）
        """
        return all(board[r][c] != 0 for r in range(3) for c in range(3))

    @staticmethod
    def _count_win_lines(board, player):
        """统计player在当前棋盘上有几条"可能获胜的线路"。
        
        "可能获胜的线路"定义：该线路上的格子全为空或player的棋子，
        且至少有一个player的棋子（即尚未被对手阻挡）。
        用于评估叉子(fork) —— 同时拥有两条胜线。
        
        Args:
            board: 3x3矩阵
            player: 要统计的玩家编号
        
        Returns:
            int: 可能获胜的线路数量 (0~3)
        """
        lines = 0
        # 统计三行三列
        for i in range(3):
            row = [board[i][j] for j in range(3)]
            if all(v in (0, player) for v in row) and any(v == player for v in row):
                lines += 1
            col = [board[j][i] for j in range(3)]
            if all(v in (0, player) for v in col) and any(v == player for v in col):
                lines += 1
        # 主对角线
        d1 = [board[i][i] for i in range(3)]
        if all(v in (0, player) for v in d1) and any(v == player for v in d1):
            lines += 1
        # 副对角线
        d2 = [board[i][2 - i] for i in range(3)]
        if all(v in (0, player) for v in d2) and any(v == player for v in d2):
            lines += 1
        return lines

    # ==================== 贪心评分核心 ====================
    def _score_move(self, board, player, r, c):
        """对将player的棋子落在(r,c)位置进行评分。
        
        采用模拟落子→评估→撤销的方式，不影响原始棋盘。
        评分规则（优先级递减）:
            100分: 直接获胜（本步即构成三连）
             90分: 阻挡对手获胜（阻止对手下一步获胜）
             50分: 创建叉子（同时创造两条胜线）
             30分: 阻挡对手叉子
             10分: 占据中心(1,1)
              5分: 占据四角
              2分: 占据四边
        
        Args:
            board: 3x3矩阵（会被临时修改后还原）
            player: 当前落子方
            r, c: 候选落子位置（行, 列）
        
        Returns:
            int: 该落子位置的评分
        """
        opponent = 2 if player == 1 else 1  # 对手编号
        score = 0

        # --- 模拟己方落子，检查直接获胜 ---
        board[r][c] = player
        if TicTacToeAI.check_winner(board, player):
            board[r][c] = 0
            return 100  # 最高优先级：直接获胜

        # --- 模拟对手落在此处，检查是否需要阻挡 ---
        board[r][c] = opponent
        if TicTacToeAI.check_winner(board, opponent):
            board[r][c] = player  # 恢复我方的模拟
            board[r][c] = 0
            return 90  # 第二优先级：阻挡对手必胜位置

        board[r][c] = player  # 恢复

        # --- 检查是否创造叉子（两条胜线） ---
        if self._count_win_lines(board, player) >= 2:
            score += 50

        # --- 检查对手在此处落子是否会创造叉子 ---
        board[r][c] = 0
        saved = board[r][c]  # 保存原始值（必定为0）
        board[r][c] = opponent
        if self._count_win_lines(board, opponent) >= 2:
            score += 30  # 阻挡对手叉子
        board[r][c] = saved

        # --- 位置基础分 ---
        if (r, c) == (1, 1):
            score += 10  # 中心最优
        elif (r, c) in [(0, 0), (0, 2), (2, 0), (2, 2)]:
            score += 5   # 四角次之
        else:
            score += 2   # 四边最次

        return score

    # ==================== 对外接口 ====================
    def get_best_move(self, board, player):
        """根据当前难度等级，返回最佳落子位置。
        
        此方法为AI的统一入口，内部根据self.difficulty分发到具体策略。
        
        Args:
            board: 3x3矩阵表示的当前棋盘状态
            player: 要落子的玩家编号（1或2）
        
        Returns:
            tuple (row, col) 或 None: 最佳落子位置；棋盘已满则返回None
        """
        opponent = 2 if player == 1 else 1
        # 收集所有空位
        empty = [(r, c) for r in range(3) for c in range(3) if board[r][c] == 0]
        if not empty:
            return None

        if self.difficulty == "beginner":
            return self._move_beginner(board, player, empty)
        elif self.difficulty == "easy":
            return self._move_easy(board, player, empty)
        else:  # hard（默认）
            return self._move_hard(board, player, empty)

    def _move_hard(self, board, player, empty):
        """困难模式：完整贪心评分，计算所有空位的评分后取最高分。
        分数相同时随机选择一个（增加对局多样性）。
        
        Returns:
            tuple (row, col): 最佳落子位置
        """
        best_score = -1
        best_moves = []
        for r, c in empty:
            s = self._score_move(board, player, r, c)
            if s > best_score:
                best_score = s
                best_moves = [(r, c)]
            elif s == best_score:
                best_moves.append((r, c))
        # 多个最高分位置时随机选一个，避免每次走相同位置
        return best_moves[0] if len(best_moves) == 1 else best_moves[np.random.randint(len(best_moves))]

    def _move_easy(self, board, player, empty):
        """简单模式：基础贪心策略，忽略叉子(fork)分析。
        
        决策优先级:
            1. 自己能赢 → 直接获胜
            2. 对手能赢 → 阻挡
            3. 位置分（中心>角>边）
        """
        opponent = 2 if player == 1 else 1
        # 1. 自己能赢就直接落子
        for r, c in empty:
            board[r][c] = player
            if TicTacToeAI.check_winner(board, player):
                board[r][c] = 0
                return (r, c)
            board[r][c] = 0
        # 2. 对手能赢就阻挡
        for r, c in empty:
            board[r][c] = opponent
            if TicTacToeAI.check_winner(board, opponent):
                board[r][c] = 0
                return (r, c)
            board[r][c] = 0
        # 3. 按位置分选择
        best_score = -1
        best_moves = []
        for r, c in empty:
            s = 10 if (r, c) == (1, 1) else (5 if (r, c) in [(0, 0), (0, 2), (2, 0), (2, 2)] else 2)
            if s > best_score:
                best_score = s
                best_moves = [(r, c)]
            elif s == best_score:
                best_moves.append((r, c))
        return best_moves[0] if len(best_moves) == 1 else best_moves[np.random.randint(len(best_moves))]

    def _move_beginner(self, board, player, empty):
        """新手模式：60%概率随机落子 + 40%概率简单贪心。
        
        故意加入随机性，让新手也有获胜机会。
        """
        if np.random.random() < 0.6:
            return empty[np.random.randint(len(empty))]  # 随机走
        return self._move_easy(board, player, empty)      # 贪心走


# ====================================================================
#                  第四部分：相机/视觉函数
# ====================================================================

class VisionSystem:
    """视觉子系统 —— 负责相机管理、坐标标定、图像识别和标注。
    
    核心功能:
        1. 相机采集：后台线程持续抓取帧，供其他模块异步读取
        2. 坐标标定：相机内参标定+棋盘仿射标定，建立像素↔世界坐标映射
        3. 颜色识别：基于HSV颜色空间检测蓝色标定点、红色末端、绿/紫棋子
        4. 棋盘分析：识别九宫格内棋子布局，稳定性滤波后输出
        5. 视差校正：补偿末端圆片高度导致的透视偏移
    """

    def __init__(self, log_callback=None):
        """
        Args:
            log_callback: 可选的外部日志回调函数，用于输出日志到GUI
        """
        self.log = log_callback or print

        # ===== 标定数据 =====
        self.camera_mtx = None       # 相机内参矩阵 (3x3)，含焦距和主点坐标
        self.camera_dist = None      # 畸变系数 (1x5): k1,k2,p1,p2,k3
        self.mapx = None             # X方向去畸变映射表（cv2.remap使用）
        self.mapy = None             # Y方向去畸变映射表
        self.affine_matrix = None    # 像素坐标→世界坐标的仿射变换矩阵 (2x3)
        self.affine_matrix_inv = None # 世界坐标→像素坐标的逆仿射变换矩阵 (2x3)
        self.grid_cells = None       # 九宫格各格的边界世界坐标: [[(xmin,xmax,ymin,ymax)*3]*3]
        self.zero_position = None    # 机器人零点（Home位）的世界坐标 (wx, wy)

        # ===== 蓝色圆片锁定机制 =====
        # 蓝色标定点是物理放置的，不会移动。首次成功识别后锁定坐标，
        # 避免后续因光照变化等因素导致仿射矩阵频繁跳动。
        self.last_blue_centroids = None   # 缓存最近一次识别的蓝色点像素坐标 (origin_pix, x_pix, y_pix)
        self._affine_locked = False       # 内在锁定标志（已成功识别过一次）
        self.blue_lock_mode = True        # 用户可切换的锁定模式（True=锁定, False=实时更新）

        # ===== 视差校正 =====
        self.camera_height = None         # 相机距棋盘的实际高度(mm)，由蓝色点自动计算
        self.parallax_enabled = True      # 是否启用视差校正

        # ===== 棋盘状态稳定性滤波 =====
        self.last_detected_board = None   # 上一帧检测到的棋盘状态（用于稳定性计数）
        self.stable_counter = 0           # 连续稳定帧数计数器
        self.last_output_board = None     # 最近一次输出的稳定棋盘状态

        # ===== 识别模式切换 =====
        self.current_mode = "board"       # 当前识别模式: "board"(棋盘识别) 或 "end"(末端追踪)

        # ===== 棋盘外棋子列表 =====
        self.outside_pieces = []          # [(颜色字母, world_x, world_y), ...] 供取子使用

        # ===== 相机采集线程 =====
        self.cap = None                   # OpenCV VideoCapture 对象
        self.frame = None                 # 最新采集的原始帧（线程安全：只有写线程和读线程）
        self.camera_running = False       # 相机线程运行标志
        self.camera_thread = None         # 相机采集后台线程

    # ============================================================
    # 相机启动/停止
    # ============================================================
    def start_camera(self, camera_index=None):
        """启动相机采集线程。
        
        启动后台线程以固定帧率持续抓取图像，主线程可通过 get_frame() 异步获取最新帧。
        
        Args:
            camera_index: USB摄像头设备索引，None则使用Config.CAMERA_INDEX
        
        Returns:
            bool: 启动成功返回True，失败返回False
        """
        if camera_index is not None:
            Config.CAMERA_INDEX = camera_index
        self.cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        if not self.cap.isOpened():
            self.log("相机打开失败！")
            return False
        self.camera_running = True
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        self.log(f"相机 {Config.CAMERA_INDEX} 已启动")
        return True

    def stop_camera(self):
        """停止相机采集线程并释放摄像头资源。"""
        self.camera_running = False
        if self.camera_thread:
            self.camera_thread.join(timeout=2)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.log("相机已关闭")

    def _camera_loop(self):
        """相机采集后台线程：循环读取帧，失败时短暂休眠避免CPU空转。"""
        while self.camera_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        """获取最新采集的原始帧（非阻塞）。
        
        Returns:
            numpy.ndarray 或 None: 最新帧；相机未启动时返回None
        """
        return self.frame

    # ============================================================
    # 去畸变
    # ============================================================
    def undistort_frame(self, frame):
        """使用标定参数对图像进行去畸变校正。
        
        Args:
            frame: 原始BGR图像
        
        Returns:
            numpy.ndarray: 去畸变后的图像；未标定则返回原图
        """
        if self.mapx is None or self.mapy is None:
            return frame
        return cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR)

    # ============================================================
    # 加载相机标定参数
    # ============================================================
    def load_camera_calib(self):
        """从文件加载相机内参和畸变参数，并计算去畸变映射表。
        
        映射表(mapx, mapy)用于cv2.remap实现高效去畸变。
        
        Returns:
            bool: 加载成功返回True
        """
        if not os.path.exists(Config.CAMERA_CALIB_PATH):
            self.log(f"未找到标定参数文件 {Config.CAMERA_CALIB_PATH}，请先运行相机标定")
            return False
        calib_data = np.load(Config.CAMERA_CALIB_PATH)
        self.camera_mtx = calib_data['mtx']          # 内参矩阵
        self.camera_dist = calib_data['dist']         # 畸变系数
        newcameramtx = calib_data['newcameramtx']     # 优化后的内参矩阵
        h, w = Config.FRAME_HEIGHT, Config.FRAME_WIDTH
        # 计算去畸变映射表（比每帧调用undistort高效）
        self.mapx, self.mapy = cv2.initUndistortRectifyMap(
            self.camera_mtx, self.camera_dist, None, newcameramtx, (w, h), 5)
        self.log("相机标定参数加载成功")
        return True

    # ============================================================
    # 加载棋盘标定参数
    # ============================================================
    def load_board_calib(self):
        """从文件加载棋盘网格和零点标定数据。
        
        Returns:
            bool: 加载成功返回True
        """
        if not os.path.exists(Config.BOARD_CALIB_PATH):
            self.log(f"未找到棋盘标定文件 {Config.BOARD_CALIB_PATH}")
            return False
        with open(Config.BOARD_CALIB_PATH, 'rb') as f:
            data = pickle.load(f)
            self.grid_cells = data.get('grid_cells', None)
            self.zero_position = data.get('zero_position', None)
            self.camera_height = data.get('camera_height', None)
        self.log("棋盘标定数据加载成功")
        if self.zero_position:
            self.log(f"零点位置: X={self.zero_position[0]:.2f}, Y={self.zero_position[1]:.2f}")
        return True

    # ============================================================
    # 加载系统初始化状态
    # ============================================================
    def load_init_state(self):
        """加载系统初始化综合状态文件。
        
        该文件包含相机标定、棋盘网格、零点位置等综合信息。
        
        Returns:
            (bool, str): (是否完全初始化, 状态描述文本)
        """
        if not os.path.exists(Config.SYSTEM_INIT_PATH):
            return False, "未初始化"
        with open(Config.SYSTEM_INIT_PATH, 'rb') as f:
            state = pickle.load(f)
        self.grid_cells = state.get('grid_cells', None)
        self.zero_position = state.get('zero_position', None)
        camera_ok = self.load_camera_calib()
        board_ok = self.grid_cells is not None
        zero_ok = self.zero_position is not None
        init_items = []
        if camera_ok:
            init_items.append("相机")
        if board_ok:
            init_items.append("棋盘")
        if zero_ok:
            init_items.append("零点")
        return (camera_ok and board_ok and zero_ok), f"已初始化: {', '.join(init_items)}" if init_items else "未初始化"

    # ============================================================
    # 保存系统初始化状态
    # ============================================================
    def save_init_state(self):
        """将当前标定状态持久化保存为系统初始化文件。"""
        state = {
            'grid_cells': self.grid_cells,
            'zero_position': self.zero_position,
            'camera_height': self.camera_height,
        }
        with open(Config.SYSTEM_INIT_PATH, 'wb') as f:
            pickle.dump(state, f)
        self.log("系统初始化状态已保存")

    # ============================================================
    # 像素 -> 世界坐标变换
    # ============================================================
    def pixel_to_world(self, pixel_points):
        """将像素坐标转换到世界坐标系（mm）。
        
        使用仿射变换矩阵进行坐标映射。
        
        Args:
            pixel_points: 像素坐标列表 [(px, py), ...]
        
        Returns:
            numpy.ndarray 或 None: 世界坐标 [(wx, wy), ...]; 仿射矩阵未建立则返回None
        """
        if self.affine_matrix is None:
            return None
        pts = np.float32(pixel_points).reshape(-1, 1, 2)
        world = cv2.transform(pts, self.affine_matrix)
        return world.reshape(-1, 2)

    # ============================================================
    # 世界 -> 像素坐标变换
    # ============================================================
    def world_to_pixel(self, world_points):
        """将世界坐标转换到像素坐标系。
        
        Args:
            world_points: 世界坐标列表 [(wx, wy), ...]
        
        Returns:
            numpy.ndarray 或 None: 像素坐标
        """
        if self.affine_matrix_inv is None:
            return None
        pts = np.float32(world_points).reshape(-1, 1, 2)
        pixel = cv2.transform(pts, self.affine_matrix_inv)
        return pixel.reshape(-1, 2)

    # ============================================================
    # 获取棋盘格索引
    # ============================================================
    def get_grid_index(self, world_x, world_y):
        """判断世界坐标点落在哪个棋盘格中。
        
        Args:
            world_x, world_y: 世界坐标（mm）
        
        Returns:
            (row, col): 棋盘格行列索引(0~2)；不在任何格子内返回(-1, -1)
        """
        if self.grid_cells is None:
            return -1, -1
        for row in range(3):
            for col in range(3):
                x_min, x_max, y_min, y_max = self.grid_cells[row][col]
                # 使用min/max兼容Y轴正向或反向的情况
                if (min(x_min, x_max) <= world_x <= max(x_min, x_max) and
                    min(y_min, y_max) <= world_y <= max(y_min, y_max)):
                    return row, col
        return -1, -1

    # ============================================================
    # 计算网格中心点
    # ============================================================
    def compute_grid_centers(self):
        """计算九宫格每个格子的中心世界坐标。
        
        Returns:
            list 或 None: [[(cx,cy)*3]*3] 二维列表; grid_cells未标定时返回None
        """
        if self.grid_cells is None:
            return None
        centers = [[None for _ in range(3)] for _ in range(3)]
        for row in range(3):
            for col in range(3):
                x_min, x_max, y_min, y_max = self.grid_cells[row][col]
                centers[row][col] = (
                    (x_min + x_max) / 2.0,
                    (y_min + y_max) / 2.0
                )
        return centers

    # ============================================================
    # 保存网格中心点
    # ============================================================
    def save_grid_centers(self):
        """将九宫格中心坐标保存到文本文件（便于查看和调试）。"""
        centers = self.compute_grid_centers()
        if centers is None:
            return
        with open(Config.GRID_CENTERS_PATH, "w") as f:
            for row in range(3):
                for col in range(3):
                    x, y = centers[row][col]
                    f.write(f"{row} {col} {x:.2f} {y:.2f}\n")
        self.log(f"棋盘格子中心点已保存到 {Config.GRID_CENTERS_PATH}")

    # ============================================================
    # 检测圆心（基于HSV颜色分割）
    # ============================================================
    def detect_circle_centroid(self, frame, hsv_lower, hsv_upper, is_red=False):
        """在图像中检测特定颜色圆片的质心坐标。
        
        处理流程:
            1. BGR→HSV色彩空间转换
            2. 根据HSV阈值生成二值掩码（红色需要合并两个范围）
            3. 形态学开/闭运算去噪
            4. 查找轮廓，通过面积和圆度过滤非圆目标
            5. 计算轮廓质心
        
        Args:
            frame: BGR格式输入图像
            hsv_lower: HSV下限阈值 np.array([H,S,V]) 或 [np.array, np.array]（红色双范围）
            hsv_upper: HSV上限阈值
            is_red: 是否为红色（需要双范围掩码合并）
        
        Returns:
            (centroids, mask): 质心列表[(cx,cy),...] 和 检测掩码图像
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if is_red:
            # 红色在HSV色环上跨越0°，需要分别检测低H和高H区域后合并
            mask1 = cv2.inRange(hsv, hsv_lower[0], hsv_upper[0])
            mask2 = cv2.inRange(hsv, hsv_lower[1], hsv_upper[1])
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

        # 形态学处理：开运算去除小噪点，闭运算填补小空洞
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 查找外部轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centroids = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # 面积滤波
            if area < Config.MIN_AREA or area > Config.MAX_AREA:
                continue
            # 圆度滤波: circularity = 4πA/P², 完美圆=1.0
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < Config.MIN_CIRCULARITY:
                continue
            # 计算图像矩得到质心
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroids.append((cx, cy))
        return centroids, mask

    # ============================================================
    # 坐标系轴判断
    # ============================================================
    def determine_axes(self, points):
        """从三个蓝色点中判断哪个是原点、X轴点、Y轴点。
        
        原理:
            三个点构成直角坐标系，其中两两之间的向量点积最小的两个向量
            应接近垂直 → 其公共点是原点O。其余两点根据与O的向量在X/Y方向
            上的投影大小来确定哪个是X轴点、哪个是Y轴点。
        
        Args:
            points: 三个像素坐标 [(px1,py1), (px2,py2), (px3,py3)]
        
        Returns:
            (origin, x_cand, y_cand): 原点、X轴点、Y轴点的像素坐标
        """
        p1, p2, p3 = points

        def vec(a, b):
            """计算从a指向b的向量"""
            return (b[0] - a[0], b[1] - a[1])

        def dot(v1, v2):
            """向量点积"""
            return v1[0] * v2[0] + v1[1] * v2[1]

        # 计算三对向量的点积绝对值，最小的一对最为垂直
        dot1 = abs(dot(vec(p1, p2), vec(p1, p3)))  # p1出发的两向量
        dot2 = abs(dot(vec(p2, p1), vec(p2, p3)))  # p2出发的两向量
        dot3 = abs(dot(vec(p3, p1), vec(p3, p2)))  # p3出发的两向量

        min_dot = min(dot1, dot2, dot3)
        origin, x_cand, y_cand = None, None, None

        # 最小点积的公共点为原点
        if min_dot == dot1:
            origin, x_cand, y_cand = p1, p2, p3
        elif min_dot == dot2:
            origin, x_cand, y_cand = p2, p1, p3
        else:
            origin, x_cand, y_cand = p3, p1, p2

        # 区分X轴点和Y轴点: X轴方向主要在水平(X像素轴), Y轴方向主要在垂直(Y像素轴)
        dx_x = abs(x_cand[0] - origin[0])  # 候选X在像素X方向的投影
        dy_x = abs(x_cand[1] - origin[1])  # 候选X在像素Y方向的投影
        dx_y = abs(y_cand[0] - origin[0])  # 候选Y在像素X方向的投影
        dy_y = abs(y_cand[1] - origin[1])  # 候选Y在像素Y方向的投影

        # Y像素方向投影更大的为Y轴点，否则为X轴点
        if (dy_x / (dx_x + 1e-5)) > (dy_y / (dx_y + 1e-5)):
            x_cand, y_cand = y_cand, x_cand  # 交换

        return origin, x_cand, y_cand

    # ============================================================
    # 自动计算相机到棋盘高度
    # ============================================================
    def _compute_camera_height(self, origin_pix, x_pix, y_pix):
        """利用已知蓝色点世界距离和像素距离，通过小孔成像原理自动计算相机高度。
        
        原理:
            相机近似竖直向下时，小孔成像关系: d_world / Z = d_pixel / f
            → 相机高度 Z = f * d_world / d_pixel
            
            使用X轴(140mm)和Y轴(95mm)分别计算后取均值，
            并用指数移动平均(EMA)减少噪声。
        
        Args:
            origin_pix: 原点O的像素坐标
            x_pix: X轴点的像素坐标
            y_pix: Y轴点的像素坐标
        """
        if self.camera_mtx is None:
            return
        fx = self.camera_mtx[0, 0]  # X方向焦距（像素单位）
        fy = self.camera_mtx[1, 1]  # Y方向焦距（像素单位）

        # 计算像素距离
        dx_px = np.linalg.norm(np.array(x_pix, dtype=np.float32) -
                               np.array(origin_pix, dtype=np.float32))
        dy_px = np.linalg.norm(np.array(y_pix, dtype=np.float32) -
                               np.array(origin_pix, dtype=np.float32))

        if dx_px > 0 and dy_px > 0:
            zx = fx * Config.WORLD_POINTS[1][0] / dx_px  # X方向: f * 140mm / dx
            zy = fy * Config.WORLD_POINTS[2][1] / dy_px  # Y方向: f * 95mm / dy
            z = (zx + zy) / 2.0
            # 指数移动平均(EMA)平滑: 90%旧值 + 10%新值
            if self.camera_height is None:
                self.camera_height = z
            else:
                self.camera_height = 0.9 * self.camera_height + 0.1 * z
    def update_affine(self, frame):
        """更新仿射变换矩阵（建立像素↔世界坐标映射）。
        
        锁定模式下：首次识别成功后使用缓存的蓝色点，不再每帧重新检测。
        实时模式下：每帧重新检测蓝色点位置更新仿射矩阵。
        
        同时自动调用_compute_camera_height计算相机高度用于视差校正。
        
        Args:
            frame: 当前相机帧（BGR格式）
        
        Returns:
            (has_affine, blue_centroids): 仿射矩阵是否有效, 检测到的蓝色点坐标列表
        """
        # 锁定模式：已有有效仿射矩阵且已锁定，直接返回缓存
        if self.blue_lock_mode and self._affine_locked and self.affine_matrix is not None:
            return True, (self.last_blue_centroids or [])

        blue_lower = Config.HSV["blue_lower"]
        blue_upper = Config.HSV["blue_upper"]
        blue_centroids, _ = self.detect_circle_centroid(frame, blue_lower, blue_upper, is_red=False)

        if len(blue_centroids) == 3:
            try:
                origin_pix, x_pix, y_pix = self.determine_axes(blue_centroids)
                src_pts = np.float32([origin_pix, x_pix, y_pix])
                # 计算仿射变换: 像素坐标→世界坐标
                self.affine_matrix = cv2.getAffineTransform(src_pts, Config.WORLD_POINTS)
                # 计算逆变换: 世界坐标→像素坐标
                self.affine_matrix_inv = cv2.getAffineTransform(
                    Config.WORLD_POINTS, src_pts)
                self.last_blue_centroids = (origin_pix, x_pix, y_pix)
                self._affine_locked = True
                # 利用蓝色点距离自动计算相机高度
                self._compute_camera_height(origin_pix, x_pix, y_pix)
                if self.blue_lock_mode:
                    self.log("蓝色圆片已锁定，仿射矩阵不再更新")
                return True, blue_centroids
            except Exception:
                pass

        # 实时模式且未检测到新蓝色点：保持上一次有效矩阵
        if not self.blue_lock_mode and self.affine_matrix is not None:
            return True, (self.last_blue_centroids or [])

        self.affine_matrix = None
        self.affine_matrix_inv = None
        return False, blue_centroids

    # ============================================================
    # 绘制标注帧（用于UI显示）
    # ============================================================
    def annotate_frame(self, frame, mode=None):
        """在相机帧上叠加可视化标注信息。
        
        根据当前模式(board/end)绘制不同的标注内容:
            - 蓝色标定点及坐标系
            - 棋盘网格线
            - 棋子位置（绿色/紫色）及匹配结果
            - 末端执行器位置及世界坐标
        
        Args:
            frame: 原始BGR帧
            mode: "board"(棋盘模式) 或 "end"(末端追踪模式)，None则用current_mode
        
        Returns:
            numpy.ndarray: 标注后的BGR图像
         """
        if mode is None:
            mode = self.current_mode
        if frame is None:
            return np.zeros((Config.FRAME_HEIGHT, Config.FRAME_WIDTH, 3), dtype=np.uint8)

        annotated = frame.copy()
        annotated = self.undistort_frame(annotated)

        # 更新仿射矩阵
        has_affine, blue_centroids = self.update_affine(annotated)

        # 绘制蓝色标定点 & 坐标系（锁定后使用缓存位置）
        if self._affine_locked and self.last_blue_centroids is not None:
            for cx, cy in self.last_blue_centroids:
                cv2.circle(annotated, (cx, cy), 10, (255, 0, 0), 2)
        elif blue_centroids:
            for cx, cy in blue_centroids:
                cv2.circle(annotated, (cx, cy), 10, (255, 0, 0), 2)

        # 绘制坐标系
        if has_affine and self.last_blue_centroids is not None:
            origin_pix, x_pix, y_pix = self.last_blue_centroids
            cv2.line(annotated, origin_pix, x_pix, (255, 0, 0), 2)
            cv2.line(annotated, origin_pix, y_pix, (255, 0, 0), 2)
            cv2.putText(annotated, "X", (x_pix[0] + 20, x_pix[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(annotated, "Y", (y_pix[0], y_pix[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(annotated, "O", (origin_pix[0] - 20, origin_pix[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # 绘制棋盘网格
        if has_affine and self.grid_cells is not None:
            self._draw_grid(annotated)

        # 模式相关绘制
        if mode == "end":
            self._annotate_end_mode(annotated, has_affine)
        else:
            self._annotate_board_mode(annotated, has_affine)

        mode_text = "END_TRACK" if mode == "end" else "BOARD_SCAN"
        color = (0, 255, 0) if has_affine else (0, 0, 255)
        cv2.putText(annotated, f"Mode: {mode_text}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if not has_affine:
            cv2.putText(annotated, "Need 3 blue points",
                        (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return annotated

    def _draw_grid(self, frame):
        """在图像上绘制九宫格网格线和行列标签。
        
        使用逆仿射变换将每个格子的世界坐标边界转换回像素坐标后绘制。
        """
        for row in range(3):
            for col in range(3):
                x_min, x_max, y_min, y_max = self.grid_cells[row][col]
                # 将格子的四个角点从世界坐标转回像素坐标
                corners_world = np.float32([
                    [x_min, y_min], [x_max, y_min],
                    [x_max, y_max], [x_min, y_max]
                ])
                corners_pixel = self.pixel_to_world_inv(corners_world)
                if corners_pixel is not None:
                    corners_pixel = corners_pixel.astype(np.int32)
                    # 绘制黄色网格线
                    cv2.polylines(frame, [corners_pixel], isClosed=True,
                                  color=(0, 255, 255), thickness=2)
                    # 绘制格子中心的行列标签
                    center_w = np.float32([[(x_min + x_max) / 2, (y_min + y_max) / 2]])
                    center_p = self.pixel_to_world_inv(center_w)
                    if center_p is not None:
                        cp = tuple(center_p[0].astype(np.int32))
                        cv2.putText(frame, f"{row},{col}", cp,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    def pixel_to_world_inv(self, world_points):
        """世界坐标 → 像素坐标 (使用存储的逆仿射矩阵，区别于world_to_pixel)。
        
        Args:
            world_points: 世界坐标列表
        
        Returns:
            numpy.ndarray 或 None: 像素坐标
        """
        if self.affine_matrix_inv is None:
            return None
        pts = np.float32(world_points).reshape(-1, 1, 2)
        pixel = cv2.transform(pts, self.affine_matrix_inv)
        return pixel.reshape(-1, 2)

    def _annotate_end_mode(self, frame, has_affine):
        """末端追踪模式标注：检测红色末端圆片，显示世界坐标和视差校正结果。
        
        仅使用第一个检测到的红色圆片（假设只有一个末端标记）。
        """
        red_lower = [Config.HSV["red_lower1"], Config.HSV["red_lower2"]]
        red_upper = [Config.HSV["red_upper1"], Config.HSV["red_upper2"]]
        red_centroids, _ = self.detect_circle_centroid(frame, red_lower, red_upper, is_red=True)

        if has_affine and len(red_centroids) > 0:
            cx, cy = red_centroids[0]
            cv2.circle(frame, (cx, cy), 12, (0, 0, 255), 3)    # 红色圆圈标注末端
            cv2.putText(frame, "Actuator", (cx + 15, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            world_pt = self.pixel_to_world([(cx, cy)])
            if world_pt is not None:
                wx, wy = world_pt[0]
                wx, wy = self.correct_parallax(wx, wy)          # 视差校正
                wx += Config.END_EFFECTOR_OFFSET_X               # 加偏置得到实际末端位置
                wy += Config.END_EFFECTOR_OFFSET_Y
                cv2.putText(frame, f"X: {wx:.1f} mm", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(frame, f"Y: {wy:.1f} mm", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "No Actuator", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    def _annotate_board_mode(self, frame, has_affine):
        """棋盘识别模式标注：检测绿色和紫色棋子，判断所在棋盘格，执行稳定性滤波。
        
        对绿色棋子标记为'G'，紫色棋子标记为'P'。
        棋子落在棋盘格外则记录到self.outside_pieces供取子使用。
        连续STABLE_FRAMES帧棋盘状态不变才确认识别结果。
        """
        if self.grid_cells is None:
            cv2.putText(frame, "Board not calibrated!", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return

        new_board = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.outside_pieces = []

        # 绿色棋子
        green_centroids, _ = self.detect_circle_centroid(
            frame, Config.HSV["green_lower"], Config.HSV["green_upper"], is_red=False)
        for cx, cy in green_centroids:
            world_pt = self.pixel_to_world([(cx, cy)])
            if world_pt is not None and has_affine:
                wx, wy = world_pt[0]
                row, col = self.get_grid_index(wx, wy)
                cv2.circle(frame, (cx, cy), 12, (0, 255, 0), -1)
                cv2.putText(frame, "G", (cx - 5, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                if row != -1:
                    new_board[row][col] = 2
                else:
                    self.outside_pieces.append(("G", wx, wy))
                # 显示世界坐标和匹配结果
                coord_text = f"({row},{col})" if row != -1 else f"OUT({wx:.0f},{wy:.0f})"
                cv2.putText(frame, coord_text, (cx + 15, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 紫色棋子
        purple_centroids, _ = self.detect_circle_centroid(
            frame, Config.HSV["purple_lower"], Config.HSV["purple_upper"], is_red=False)
        for cx, cy in purple_centroids:
            world_pt = self.pixel_to_world([(cx, cy)])
            if world_pt is not None and has_affine:
                wx, wy = world_pt[0]
                row, col = self.get_grid_index(wx, wy)
                cv2.circle(frame, (cx, cy), 12, (128, 0, 128), -1)
                cv2.putText(frame, "P", (cx - 5, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                if row != -1:
                    new_board[row][col] = 1
                else:
                    self.outside_pieces.append(("P", wx, wy))
                # 显示世界坐标和匹配结果
                coord_text = f"({row},{col})" if row != -1 else f"OUT({wx:.0f},{wy:.0f})"
                cv2.putText(frame, coord_text, (cx + 15, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 0, 128), 2)

        # 稳定性检查
        if has_affine:
            current = np.array(new_board)
            if self.last_detected_board is None:
                self.last_detected_board = current.copy()
                self.stable_counter = 1
            elif np.array_equal(current, self.last_detected_board):
                self.stable_counter += 1
            else:
                self.stable_counter = 0
                self.last_detected_board = current.copy()

            if self.stable_counter >= Config.STABLE_FRAMES:
                if self.last_output_board is None or not np.array_equal(current, self.last_output_board):
                    self.last_output_board = current.copy()
                    # 通过日志输出
                    board_str = "\n".join(str(row) for row in new_board)
                    self.log(f"棋盘状态稳定:\n{board_str}")
                    if self.outside_pieces:
                        for color, wx, wy in self.outside_pieces:
                            self.log(f"  棋盘外{color}棋子: ({wx:.2f}, {wy:.2f}) mm")

    def get_stable_board(self):
        """获取当前经过稳定性滤波确认的棋盘状态。
        
        Returns:
            numpy.ndarray: 3x3棋盘矩阵；无稳定输出时返回全零矩阵
        """
        if self.last_output_board is not None:
            return self.last_output_board.copy()
        return np.zeros((3, 3), dtype=int)

    def correct_parallax(self, world_x, world_y):
        """对视差效应进行校正：补偿末端圆片高度导致的透视偏移。
        
        校正原理（小孔成像，相机近似竖直向下）:
            末端圆片距相机高度 = H-h（H=相机高度, h=末端圆片高度）
            棋盘平面距相机高度 = H
            → 实际世界坐标 w_true = w_measured * (H-h)/H + w_center * h/H
            
            其中w_center为光轴（图像中心）对应的世界坐标。
            相机高度H由蓝色标定点通过小孔成像自动计算。
        
        Args:
            world_x, world_y: 未校正的测量世界坐标（mm）
        
        Returns:
            (wx, wy): 视差校正后的世界坐标
        """
        if not self.parallax_enabled:
            return world_x, world_y
        if self.affine_matrix is None:
            return world_x, world_y
        H = self.camera_height
        if H is None:
            # 相机高度尚未计算，回退到硬编码默认值
            self.log("相机高度未计算，使用默认值")
            H = Config.CAMERA_HEIGHT_MM
        h = Config.END_EFFECTOR_HEIGHT_MM
        if H <= 0 or h <= 0:
            return world_x, world_y

        # 计算图像中心对应的世界坐标（光轴投影点）
        cx_pix = Config.FRAME_WIDTH / 2.0
        cy_pix = Config.FRAME_HEIGHT / 2.0
        center_world = self.pixel_to_world([(cx_pix, cy_pix)])
        if center_world is None:
            return world_x, world_y
        wx_c, wy_c = center_world[0]

        # 小孔成像比例关系
        scale = (H - h) / H
        wx = world_x * scale + wx_c * (h / H)
        wy = world_y * scale + wy_c * (h / H)
        return wx, wy

    def get_end_effector_world(self):
        """获取末端执行器的世界坐标（已做视差校正和固定偏置补偿）。
        
        处理流程:
            1. 取当前帧并去畸变
            2. 检测红色圆片
            3. 更新仿射矩阵（确保坐标系有效）
            4. 像素→世界坐标转换
            5. 视差校正
            6. 加上红色圆片到实际末端的固定偏置
        
        Returns:
            tuple (wx, wy) 或 None: 末端执行器世界坐标(mm)；检测失败返回None
        """
        if self.frame is None:
            return None
        frame = self.undistort_frame(self.frame)
        red_lower = [Config.HSV["red_lower1"], Config.HSV["red_lower2"]]
        red_upper = [Config.HSV["red_upper1"], Config.HSV["red_upper2"]]
        red_centroids, _ = self.detect_circle_centroid(frame, red_lower, red_upper, is_red=True)
        if len(red_centroids) == 0:
            return None
        self.update_affine(frame)  # 确保仿射矩阵有效
        if self.affine_matrix is None:
            return None
        world_pt = self.pixel_to_world([red_centroids[0]])
        if world_pt is not None:
            wx, wy = world_pt[0]
            wx, wy = self.correct_parallax(wx, wy)     # 视差校正
            # 红色圆片与末端实际位置存在固定偏置
            wx += Config.END_EFFECTOR_OFFSET_X
            wy += Config.END_EFFECTOR_OFFSET_Y
            return (wx, wy)
        return None


# ====================================================================
#                  第五部分：串口通信管理器
# ====================================================================

class SerialManager:
    """串口通信管理器 —— 封装与机器人下位机的串口通信。
    
    指令协议格式: 
        两字母命令 + 可选参数 + '#' 结束符
        例如: "VX900#" = 设置X轴速度900
              "FX#"   = X轴正方向
              "SX#"   = X轴启动
              "TX#"   = X轴停止
              "PU#"   = 吸盘吸起
              "PD#"   = 吸盘放下
    """

    def __init__(self, log_callback=None):
        self.log = log_callback or print
        self.ser = None              # pyserial Serial对象
        self.running = False         # 后台读取线程运行标志
        self._thread = None          # 后台读取线程
        self._lock = threading.Lock() # 线程锁，保护串口写操作和received_data
        self.received_data = []       # 接收到的数据缓冲区

    # ==================== 串口开关 ====================
    def open(self, port, baud):
        """打开串口连接并启动后台读取线程。
        
        Args:
            port: 串口名称（如 "COM3"）
            baud: 波特率（如 115200）
        
        Returns:
            bool: 打开成功返回True
        """
        if self.ser and self.ser.is_open:
            self.close()
        try:
            self.ser = serial.Serial(port, baud, timeout=Config.SERIAL_TIMEOUT)
            self.running = True
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
            self.log(f"串口 {port} 已打开，波特率 {baud}")
            return True
        except Exception as e:
            self.log(f"串口打开失败: {e}")
            return False

    def close(self):
        """关闭串口连接并停止后台读取线程。"""
        self.running = False
        if self._thread:
            self._thread.join(timeout=1)
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.log("串口已关闭")

    def is_open(self):
        """检查串口是否已打开。
        
        Returns:
            bool: 串口连接状态
        """
        return self.ser is not None and self.ser.is_open

    # ==================== 发送指令 ====================
    def send(self, cmd):
        """发送原始指令字符串到下位机（线程安全）。
        
        Args:
            cmd: 指令字符串（例如 "VX900#"）
        
        Returns:
            bool: 发送成功返回True
        """
        if not self.is_open():
            self.log("错误: 串口未打开")
            return False
        try:
            with self._lock:
                self.ser.write(cmd.encode())
            return True
        except Exception as e:
            self.log(f"发送失败: {e}")
            return False

    # ==================== 便捷控制指令 ====================
    def enable_all(self):
        """使能所有轴（解除电机抱闸）。"""
        self.send("EX#")
        time.sleep(0.02)
        self.send("EY#")

    def disable_all(self):
        """失能所有轴（电机自由/抱闸）。"""
        self.send("LX#")
        time.sleep(0.02)
        self.send("LY#")

    def set_speed_x(self, speed):
        """设置X轴速度值（自动钳位到[0, MAX_SPEED]范围）。"""
        speed = max(0, min(Config.MAX_SPEED, int(speed)))
        self.send(f"VX{speed}#")

    def set_speed_y(self, speed):
        """设置Y轴速度值（自动钳位到[0, MAX_SPEED]范围）。"""
        speed = max(0, min(Config.MAX_SPEED, int(speed)))
        self.send(f"VY{speed}#")

    def set_direction_x(self, forward):
        """设置X轴运动方向。
        
        Args:
            forward: True=正方向(FX), False=反方向(BX)
        """
        self.send("FX#" if forward else "BX#")

    def set_direction_y(self, forward):
        """设置Y轴运动方向。
        
        Args:
            forward: True=正方向(FY), False=反方向(BY)
        """
        self.send("FY#" if forward else "BY#")

    def start_x(self):
        """启动X轴运动（以当前设置的速度和方向）。"""
        self.send("SX#")

    def start_y(self):
        """启动Y轴运动。"""
        self.send("SY#")

    def stop_x(self):
        """停止X轴运动。"""
        self.send("TX#")

    def stop_y(self):
        """停止Y轴运动。"""
        self.send("TY#")

    def stop_all(self):
        """同时停止X和Y轴运动。"""
        self.send("TX#")
        time.sleep(0.02)
        self.send("TY#")

    def suction_on(self):
        """吸盘吸起（抓取棋子）。"""
        self.send("PU#")

    def suction_off(self):
        """吸盘放下（释放棋子）。"""
        self.send("PD#")

    # ==================== 后台读取 ====================
    def _read_loop(self):
        """后台线程：持续读取串口接收数据，存入received_data缓冲区。"""
        while self.running and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    data = self.ser.read_all().decode('utf-8', errors='ignore')
                    if data:
                        with self._lock:
                            self.received_data.append(data.strip())
                time.sleep(0.01)
            except Exception:
                break

    def get_received(self):
        """获取并清空串口接收缓冲区（线程安全）。
        
        Returns:
            list: 接收到的数据行列表
        """
        with self._lock:
            data = self.received_data.copy()
            self.received_data.clear()
        return data


# ====================================================================
#                  第六部分：视觉伺服控制器
# ====================================================================

class VisualServoController:
    """视觉伺服控制器 —— 基于视觉反馈的闭环位置控制。
    
    核心原理:
        以5Hz频率读取末端执行器的世界坐标（通过相机视觉反馈），
        计算与目标位置的误差，根据误差大小动态调节运动速度和方向，
        通过串口发送控制指令给下位机，实现精确的伺服定位。
        
        靠近目标时自动降速（LOW_SPEED），到位后停止（STOP_TOLERANCE）。
    """

    def __init__(self, vision, serial_mgr, log_callback=None):
        self.vision = vision            # VisionSystem实例，提供末端世界坐标
        self.serial = serial_mgr        # SerialManager实例，发送控制指令
        self.log = log_callback or print
        self._stop_flag = False         # 紧急停止标志

    def stop(self):
        """设置紧急停止标志，中断当前运动。"""
        self._stop_flag = True

    def go_home(self):
        """速度控制回零：将末端移动到标定的零点位置。
        
        Returns:
            bool: 成功到达零点返回True
        """
        if self.vision.zero_position is None:
            self.log("错误：零点未标定，无法回零")
            return False
        self._stop_flag = False
        self.log(f"开始回零 -> 目标: X={self.vision.zero_position[0]:.1f}, Y={self.vision.zero_position[1]:.1f}")
        return self._move_to_target(
            self.vision.zero_position[0],
            self.vision.zero_position[1]
        )

    def move_to_grid(self, row, col):
        """移动到指定棋盘格的中心位置。
        
        Args:
            row, col: 棋盘格行列索引 (0~2)
        
        Returns:
            bool: 成功到达返回True
        """
        centers = self.vision.compute_grid_centers()
        if centers is None:
            self.log("错误：棋盘未标定")
            return False
        self._stop_flag = False
        target = centers[row][col]
        self.log(f"移动到棋盘格 ({row},{col}) -> X={target[0]:.1f}, Y={target[1]:.1f}")
        return self._move_to_target(target[0], target[1])

    def move_to_position(self, target_x, target_y):
        """移动到指定的世界坐标位置。
        
        Args:
            target_x, target_y: 目标世界坐标（mm）
        
        Returns:
            bool: 成功到达返回True
        """
        self._stop_flag = False
        self.log(f"移动到目标 -> X={target_x:.1f}, Y={target_y:.1f}")
        return self._move_to_target(target_x, target_y)

    def _move_to_target(self, target_x, target_y):
        """核心伺服控制循环：以约5Hz频率控制机器人移动到目标位置。
        
        控制逻辑:
            1. 使能电机
            2. 循环读取末端世界坐标
            3. 计算XY轴误差和总距离
            4. 根据距离判断是否到位（STOP_TOLERANCE）
            5. 距离小于APPROACH_DISTANCE时切换为低速
            6. 控制每个轴的方向、速度、启停
            7. 按CONTROL_PERIOD控制循环频率
        
        Args:
            target_x, target_y: 目标世界坐标（mm）
        
        Returns:
            bool: 成功到达目标返回True
        """
        self.serial.enable_all()

        arrived = False
        last_time = time.time()

        while not self._stop_flag and not arrived:
            # 获取当前末端位置
            current_pos = self.vision.get_end_effector_world()
            if current_pos is None:
                time.sleep(0.05)
                continue

            curr_x, curr_y = current_pos
            dx = target_x - curr_x  # X轴误差（正值需正向移动）
            dy = target_y - curr_y  # Y轴误差
            dist = np.sqrt(dx ** 2 + dy ** 2)  # 欧氏距离

            # 到达判断：总距离小于停止容差
            if dist < Config.STOP_TOLERANCE:
                self.serial.stop_all()
                self.log(f"已到达目标 (误差 {dist:.1f}mm)")
                arrived = True
                break

            # 自适应速度：远距离用默认速度，近距离用低速防止过冲
            if dist < Config.APPROACH_DISTANCE:
                speed = Config.LOW_SPEED
            else:
                speed = Config.DEFAULT_SPEED

            # X轴独立控制
            if abs(dx) > Config.STOP_TOLERANCE:
                self.serial.set_direction_x(dx > 0)     # 误差>0 → 正方向
                self.serial.set_speed_x(speed)
                self.serial.start_x()
            else:
                self.serial.stop_x()

            # Y轴独立控制
            if abs(dy) > Config.STOP_TOLERANCE:
                self.serial.set_direction_y(dy > 0)
                self.serial.set_speed_y(speed)
                self.serial.start_y()
            else:
                self.serial.stop_y()

            # 控制频率5Hz：不足一个周期的部分用sleep补齐
            elapsed = time.time() - last_time
            if elapsed < Config.CONTROL_PERIOD:
                time.sleep(Config.CONTROL_PERIOD - elapsed)
            last_time = time.time()

        self.serial.stop_all()
        return arrived


# ====================================================================
#                  第七部分：标定对话框（OpenCV窗口模式）
# ====================================================================

class CalibrationDialogs:
    """标定过程管理 —— 使用OpenCV原生窗口进行交互式标定。
    
    包含两个标定流程:
        1. calibrate_camera: 相机内参标定（使用标准棋盘格）
        2. calibrate_board: 棋盘网格标定 + 零点标定（使用蓝色圆片+鼠标点击）
    """

    @staticmethod
    def calibrate_camera(vision, log):
        """相机内参标定：使用标准棋盘格采集多角度图像，计算内参和畸变系数。
        
        流程:
            1. 打开实时预览窗口
            2. 用户在不同角度展示棋盘格
            3. 按空格键保存有效帧（棋盘格角点检测成功）
            4. 至少采集MIN_CALIB_IMAGES张后ESC退出
            5. 调用cv2.calibrateCamera计算内参/畸变
            6. 计算重投影误差评估标定质量
            7. 保存参数到CAMERA_CALIB_PATH
        
        Args:
            vision: VisionSystem实例
            log: 日志回调函数
        
        Returns:
            bool: 标定成功返回True
        """
        log("=" * 40)
        log("相机标定模式启动")
        log("请展示棋盘格，按空格键保存图像，按ESC退出")

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        objp = np.zeros((Config.CHESSBOARD_CORNER_SIZE[0] * Config.CHESSBOARD_CORNER_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:Config.CHESSBOARD_CORNER_SIZE[0],
                      0:Config.CHESSBOARD_CORNER_SIZE[1]].T.reshape(-1, 2)
        objp *= Config.SQUARE_SIZE_MM
        obj_points, img_points = [], []

        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        if not cap.isOpened():
            log("相机打开失败！")
            return False

        cv2.namedWindow("Camera_Calibration", cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ret_corner, corners = cv2.findChessboardCorners(gray, Config.CHESSBOARD_CORNER_SIZE, None)

            if ret_corner:
                corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                cv2.drawChessboardCorners(frame, Config.CHESSBOARD_CORNER_SIZE, corners_sub, ret_corner)
                cv2.putText(frame, "Corner OK - SPACE to save", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No Chessboard", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, f"Saved: {len(obj_points)}/{Config.MIN_CALIB_IMAGES}",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.imshow("Camera_Calibration", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord(' ') and ret_corner:
                obj_points.append(objp)
                img_points.append(corners_sub)
                log(f"已保存第{len(obj_points)}张图像")

        cap.release()
        cv2.destroyWindow("Camera_Calibration")

        if len(obj_points) < Config.MIN_CALIB_IMAGES:
            log(f"标定失败！图片不足 {Config.MIN_CALIB_IMAGES} 张")
            return False

        log("正在计算标定参数...")
        h, w = Config.FRAME_HEIGHT, Config.FRAME_WIDTH
        ret_calib, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, (w, h), None, None)
        if not ret_calib:
            log("标定计算失败！")
            return False

        total_error = 0
        for i in range(len(obj_points)):
            img_points2, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(img_points[i], img_points2, cv2.NORM_L2) / len(img_points2)
            total_error += error
        mean_error = total_error / len(obj_points)

        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
        np.savez(Config.CAMERA_CALIB_PATH, mtx=mtx, dist=dist, newcameramtx=newcameramtx, roi=roi)

        log(f"相机标定完成！平均误差：{mean_error:.3f} 像素")
        return True

    @staticmethod
    def calibrate_board(vision, log):
        """棋盘标定 + 零点标定：通过鼠标点击建立九宫格世界坐标系和机器人零点。
        
        流程:
            1. 识别三个蓝色标定点，建立像素→世界仿射变换
            2. 用户依次点击中心格子的四个角点: 左上→右上→右下→左下
            3. 根据点击顺序推断九宫格各格边界（避免Y轴方向混淆）
            4. 按 'n' 进入零点标定阶段
            5. 点击机器人末端所在位置作为零点
            6. 自动保存所有标定数据
        
        关键设计:
            - 使用用户点击顺序(左上→右上→右下→左下)直接确定方向，
              避免min/max推断导致的Y轴方向错误
            - 蓝色HSV滑条可实时调节，便于适应不同光照条件
        
        Args:
            vision: VisionSystem实例
            log: 日志回调函数
        
        Returns:
            bool: 零点标定成功返回True
        """
        if not vision.load_camera_calib():
            log("请先完成相机标定")
            return False

        # 解除仿射锁定，允许标定过程中重新检测蓝色圆片
        vision._affine_locked = False
        vision.last_blue_centroids = None

        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        if not cap.isOpened():
            log("相机打开失败！")
            return False

        cv2.namedWindow("Board_Calibration", cv2.WINDOW_NORMAL)
        cv2.namedWindow("HSV_Blue_Adjust", cv2.WINDOW_NORMAL)

        # 蓝色HSV滑条
        cv2.createTrackbar("Blue_H_Low", "HSV_Blue_Adjust", 29, 179, lambda x: None)
        cv2.createTrackbar("Blue_H_High", "HSV_Blue_Adjust", 155, 179, lambda x: None)
        cv2.createTrackbar("Blue_S_Low", "HSV_Blue_Adjust", 64, 255, lambda x: None)
        cv2.createTrackbar("Blue_S_High", "HSV_Blue_Adjust", 226, 255, lambda x: None)
        cv2.createTrackbar("Blue_V_Low", "HSV_Blue_Adjust", 50, 255, lambda x: None)
        cv2.createTrackbar("Blue_V_High", "HSV_Blue_Adjust", 255, 255, lambda x: None)

        log("=" * 60)
        log("棋盘标定模式启动")
        log("1) 放置三个蓝色圆片建立坐标系")
        log("2) 依次点击中间格子的四个角点: 左上->右上->右下->左下")
        log("3) 按 'n' 进入零点标定：点击机器人末端所在位置")
        log("按 'c' 清除点击点，按 'q' 退出")
        log("=" * 60)

        click_points = []  # 四角点
        zero_point = None  # 零点(像素坐标)
        zero_phase = False

        def mouse_cb(event, x, y, flags, param):
            nonlocal click_points, zero_point, zero_phase
            if event == cv2.EVENT_LBUTTONDOWN:
                if zero_phase:
                    zero_point = (x, y)
                    log(f"零点已记录: ({x}, {y})")
                elif len(click_points) < 4:
                    click_points.append((x, y))
                    log(f"角点 {len(click_points)}: ({x}, {y})")

        cv2.setMouseCallback("Board_Calibration", mouse_cb)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = vision.undistort_frame(frame)

            b_hl = cv2.getTrackbarPos("Blue_H_Low", "HSV_Blue_Adjust")
            b_hh = cv2.getTrackbarPos("Blue_H_High", "HSV_Blue_Adjust")
            b_sl = cv2.getTrackbarPos("Blue_S_Low", "HSV_Blue_Adjust")
            b_sh = cv2.getTrackbarPos("Blue_S_High", "HSV_Blue_Adjust")
            b_vl = cv2.getTrackbarPos("Blue_V_Low", "HSV_Blue_Adjust")
            b_vh = cv2.getTrackbarPos("Blue_V_High", "HSV_Blue_Adjust")
            blue_lower = np.array([b_hl, b_sl, b_vl])
            blue_upper = np.array([b_hh, b_sh, b_vh])

            blue_centroids, _ = vision.detect_circle_centroid(
                frame, blue_lower, blue_upper, is_red=False)

            is_affine_ok = False
            if len(blue_centroids) == 3:
                try:
                    origin_pix, x_pix, y_pix = vision.determine_axes(blue_centroids)
                    src_pts = np.float32([origin_pix, x_pix, y_pix])
                    vision.affine_matrix = cv2.getAffineTransform(src_pts, Config.WORLD_POINTS)
                    vision.affine_matrix_inv = cv2.getAffineTransform(
                        Config.WORLD_POINTS, src_pts)
                    cv2.line(frame, origin_pix, x_pix, (255, 0, 0), 2)
                    cv2.line(frame, origin_pix, y_pix, (255, 0, 0), 2)
                    cv2.putText(frame, "X", (x_pix[0] + 20, x_pix[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    cv2.putText(frame, "Y", (y_pix[0], y_pix[1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    cv2.putText(frame, "O", (origin_pix[0] - 20, origin_pix[1] + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    is_affine_ok = True
                except Exception:
                    is_affine_ok = False

            # 绘制点击点
            for i, pt in enumerate(click_points):
                cv2.circle(frame, pt, 8, (0, 255, 255), -1)
                cv2.putText(frame, str(i + 1), (pt[0] + 10, pt[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if zero_point:
                cv2.circle(frame, zero_point, 10, (0, 0, 255), -1)
                cv2.putText(frame, "ZERO", (zero_point[0] + 15, zero_point[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            phase_text = "ZERO_PHASE" if zero_phase else "GRID_PHASE"
            cv2.putText(frame, f"Phase: {phase_text} | Points: {len(click_points)}/4",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if is_affine_ok else (0, 0, 255), 2)

            if not zero_phase:
                cv2.putText(frame, "Click 4 corners | Press 'n' for zero",
                            (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            cv2.imshow("Board_Calibration", frame)

            # 检查是否完成网格标定
            if len(click_points) == 4 and is_affine_ok and not zero_phase:
                corners_world = vision.pixel_to_world(click_points)
                if corners_world is not None and len(corners_world) == 4:
                    # 用户点击顺序: [0]=左上, [1]=右上, [2]=右下, [3]=左下
                    # 直接使用点击顺序确定各角的世界坐标，避免min/max导致的Y轴方向错误
                    tl_world = corners_world[0]  # 左上角世界坐标
                    tr_world = corners_world[1]  # 右上角世界坐标
                    br_world = corners_world[2]  # 右下角世界坐标
                    bl_world = corners_world[3]  # 左下角世界坐标

                    # 中心格子的四条边（世界坐标）
                    x_left = (tl_world[0] + bl_world[0]) / 2.0   # 左边界x
                    x_right = (tr_world[0] + br_world[0]) / 2.0  # 右边界x
                    y_top = (tl_world[1] + tr_world[1]) / 2.0     # 上边界y
                    y_bottom = (bl_world[1] + br_world[1]) / 2.0  # 下边界y

                    grid_w = x_right - x_left  # 格子宽度（应为正值）
                    grid_h = y_bottom - y_top

                    vision.grid_cells = [[None] * 3 for _ in range(3)]
                    for row in range(3):
                        for col in range(3):
                            x_min = x_left + (col - 1) * grid_w
                            x_max = x_left + col * grid_w
                            y_min = y_top + (row - 1) * grid_h
                            y_max = y_top + row * grid_h
                            vision.grid_cells[row][col] = (x_min, x_max, y_min, y_max)

                    log("网格标定完成！现在进入零点标定阶段...")
                    zero_phase = True
                    # 重置点击点（保留网格）
                    click_points = []

            # 检查零点是否已设置
            if zero_point is not None and zero_phase:
                world_zero = vision.pixel_to_world([zero_point])
                if world_zero is not None:
                    vision.zero_position = tuple(world_zero[0])
                    log(f"零点标定完成！X={vision.zero_position[0]:.2f}, Y={vision.zero_position[1]:.2f}")
                    # 保存
                    data = {
                        'grid_cells': vision.grid_cells,
                        'zero_position': vision.zero_position,
                    }
                    with open(Config.BOARD_CALIB_PATH, 'wb') as f:
                        pickle.dump(data, f)
                    vision.save_grid_centers()
                    vision.save_init_state()
                    log("棋盘标定数据和零点已全部保存")
                    break

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                log("用户退出标定")
                break
            if key == ord('c'):
                click_points.clear()
                zero_point = None
                zero_phase = False
                log("已清除所有点击点")
            if key == ord('n') and is_affine_ok and len(click_points) == 4:
                zero_phase = True
                log("进入零点标定阶段，点击机器人末端位置")

        cap.release()
        cv2.destroyAllWindows()
        return vision.zero_position is not None


# ====================================================================
#                  第八部分：手柄遥控管理器
# ====================================================================

class GamepadManager:
    """PS手柄管理器 —— 非阻塞式手柄输入处理。
    
    使用pygame库读取手柄事件，即使手柄未连接也不影响程序正常运行。
    提供摇杆读取、按钮状态查询、边缘触发(按下瞬间)检测等功能。
    
    DualSense按钮映射:
        Cross(0)    = 吸起棋子
        Circle(1)   = 进入遥控模式
        Square(2)   = 结束遥控/停止
        Triangle(3) = 放下棋子
    """

    # DualSense 按钮编号映射
    BTN_CROSS = 0       # × 按钮
    BTN_CIRCLE = 1      # ○ 按钮
    BTN_SQUARE = 2      # □ 按钮
    BTN_TRIANGLE = 3    # △ 按钮

    def __init__(self):
        self.available = False             # 手柄是否可用
        self.controller = None             # pygame Joystick对象
        self._joystick_x = 0.0             # 左摇杆X值 (-1.0 ~ 1.0)
        self._joystick_y = 0.0             # 左摇杆Y值 (-1.0 ~ 1.0)
        self._buttons_pressed = set()      # 当前按下的按钮集合
        self._buttons_just_pressed = set() # 本帧刚按下的按钮（边缘触发）
        self._lock = threading.Lock()      # 线程锁保护摇杆和按钮状态

    def init(self):
        """初始化pygame和手柄子系统。
        
        Returns:
            bool: 检测到手柄返回True，否则返回False（程序继续运行）
        """
        try:
            pygame.init()
            pygame.joystick.init()
            count = pygame.joystick.get_count()
            if count == 0:
                return False
            self.controller = pygame.joystick.Joystick(0)
            self.controller.init()
            self.available = True
            return True
        except Exception:
            return False

    def poll(self):
        """轮询手柄事件（非阻塞），更新摇杆和按钮状态。
        
        需要在主线程或专用线程中周期性调用（如每帧一次）。
        """
        if not self.available:
            return
        prev_pressed = self._buttons_pressed.copy()
        for event in pygame.event.get():
            if event.type == pygame.JOYAXISMOTION:
                with self._lock:
                    self._joystick_x = self.controller.get_axis(0)  # 左摇杆X轴
                    self._joystick_y = self.controller.get_axis(1)  # 左摇杆Y轴
            elif event.type == pygame.JOYBUTTONDOWN:
                self._buttons_pressed.add(event.button)
            elif event.type == pygame.JOYBUTTONUP:
                self._buttons_pressed.discard(event.button)
        # 计算本帧刚按下的按钮 = 当前按下 - 上一帧按下
        self._buttons_just_pressed = self._buttons_pressed - prev_pressed

    def get_joystick(self):
        """获取左摇杆位置，自动应用0.2死区。
        
        Returns:
            (x, y): 摇杆值 (-1.0~1.0)，死区内返回(0.0, 0.0)
        """
        with self._lock:
            x = self._joystick_x if abs(self._joystick_x) > 0.2 else 0.0
            y = self._joystick_y if abs(self._joystick_y) > 0.2 else 0.0
        return x, y

    def is_pressed(self, btn):
        """查询按钮是否处于按下状态（持续触发）。
        
        Args:
            btn: 按钮编号
        
        Returns:
            bool: 按钮当前是否按下
        """
        return btn in self._buttons_pressed

    def just_pressed(self, btn):
        """查询按钮是否在本帧刚刚被按下（边缘触发，只触发一次）。
        
        Args:
            btn: 按钮编号
        
        Returns:
            bool: 按钮是否在本帧刚按下
        """
        return btn in self._buttons_just_pressed

    def clear_just_pressed(self):
        """清除所有边缘触发标记（避免重复响应同一事件）。"""
        self._buttons_just_pressed.clear()

    def quit(self):
        """释放pygame和手柄资源。"""
        if self.available:
            self.available = False
            if self.controller:
                self.controller.quit()
        pygame.joystick.quit()
        pygame.quit()


# ====================================================================
#                  第九部分：主UI
# ====================================================================

class TTTrobotApp:
    """井字棋机器人上位机主应用 —— 整合所有子系统的GUI界面。
    
    职责:
        1. UI构建与管理：Tkinter界面布局（相机、棋盘、机器人控制、日志）
        2. 子系统协调：统一管理VisionSystem、SerialManager、VisualServoController、
                       TicTacToeAI、GamepadManager
        3. FSM状态机调度：_fsm_loop()主循环驱动机器人完成完整的游戏流程
        4. 用户输入验证：检测用户操作是否合规（覆盖、多放、拿取等违规行为）
        5. 手柄遥控支持：等待用户阶段可切换为手柄遥控模式
    
    FSM主循环流程:
        IDLE → CONFIGURED → HOME(回零) → BOARD_SCAN(首次扫描) → 
        [如果是后手] WAIT_USER(等待用户) → 
        主循环: AI_CALCULATE → PICK_PIECE(取子) → PLACE_PIECE(落子) → 
                HOME(回零) → 检查胜负 → WAIT_USER(等待用户) → 检查胜负 → 循环
        → GAME_OVER → IDLE
    """

    def __init__(self, root):
        self.root = root
        self.root.title("TTTrobot - 井字棋机器人上位机")
        self.root.geometry("1400x800")
        self.root.configure(bg=Config.UI_COLORS["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)  # 关闭窗口时触发清理

        # ===== 核心子系统实例化 =====
        self.vision = VisionSystem(log_callback=self.add_log)
        self.serial_mgr = SerialManager(log_callback=self.add_log)
        self.servo = VisualServoController(self.vision, self.serial_mgr, log_callback=self.add_log)
        self.ai = TicTacToeAI()
        self.gamepad = GamepadManager()

        # ===== 状态机变量 =====
        self.fsm_state = FSMState.IDLE           # 当前FSM状态
        self.init_complete = False                # 系统初始化是否完成
        self.robot_mode = RobotMode.FIRST_HAND    # 先手/后手模式
        self.robot_piece = 1                      # 机器人棋子颜色: 1=紫色, 2=绿色
        self.user_piece = 2                       # 用户棋子颜色
        self.board_state = np.zeros((3, 3), dtype=int)      # 当前棋盘状态
        self.prev_board_state = np.zeros((3, 3), dtype=int) # 上一次确认的棋盘状态(用于检测变化)
        self.ai_move = None                       # AI计算出的落子位置 (row, col)
        self.running = False                      # 机器人运行标志
        self._fsm_thread = None                   # FSM主循环后台线程

        # ===== 构建UI =====
        self._build_ui()

        # ===== 加载持久化配置 =====
        if Config.load_hsv():
            self.add_log("HSV参数已从文件加载")
        else:
            self.add_log("未找到HSV配置文件，使用默认参数")

        # ===== 初始化手柄 =====
        if self.gamepad.init():
            self.add_log(f"手柄已连接: {self.gamepad.controller.get_name()}")
        else:
            self.add_log("未检测到PS手柄，遥控模式不可用")

        # 检查系统初始化状态
        self._check_init_state()

    # ===================== 日志 =====================
    def add_log(self, msg):
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)

    def clear_log(self):
        self.log_text.delete(1.0, tk.END)

    # ===================== 初始化状态检查 =====================
    def _check_init_state(self):
        ok, msg = self.vision.load_init_state()
        if ok:
            self.init_complete = True
            self.fsm_state = FSMState.CONFIGURED
            self.status_label.config(text=msg, fg="green")
            self.add_log(f"系统状态: {msg}")
        else:
            self.status_label.config(text=msg, fg="orange")
            self.add_log(f"系统状态: {msg}")

    # ===================== UI构建 =====================
    def _build_ui(self):
        # 顶部工具栏
        self._build_toolbar()

        # 主内容区
        main_frame = tk.Frame(self.root, bg=Config.UI_COLORS["bg"])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 左侧: 相机 + 串口
        left_frame = tk.Frame(main_frame, bg=Config.UI_COLORS["bg"])
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self._build_camera_area(left_frame)
        self._build_serial_area(left_frame)

        # 右侧: 棋盘 + 机器人 + 日志
        right_frame = tk.Frame(main_frame, bg=Config.UI_COLORS["bg"])
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        r_top = tk.Frame(right_frame, bg=Config.UI_COLORS["bg"])
        r_top.pack(fill=tk.BOTH, expand=True)
        self._build_board_area(r_top)
        self._build_robot_area(r_top)

        self._build_log_area(right_frame)

    def _build_toolbar(self):
        toolbar = tk.Frame(self.root, bg="#e0e0e0", height=35)
        toolbar.pack(fill=tk.X, padx=5, pady=2)

        self.status_label = tk.Label(toolbar, text="系统状态: 空闲", bg="#e0e0e0",
                                     font=("微软雅黑", 10, "bold"), fg="blue")
        self.status_label.pack(side=tk.LEFT, padx=10)

        self.fsm_label = tk.Label(toolbar, text="FSM: IDLE", bg="#e0e0e0",
                                  font=("微软雅黑", 10), fg="#555")
        self.fsm_label.pack(side=tk.LEFT, padx=20)

        self._build_init_buttons(toolbar)

    def _build_init_buttons(self, toolbar):
        self.btn_cam_calib = tk.Button(toolbar, text="相机标定", bg="#e3f2fd",
                                       font=("微软雅黑", 9), command=self.run_camera_calibration)
        self.btn_cam_calib.pack(side=tk.RIGHT, padx=3)

        self.btn_board_calib = tk.Button(toolbar, text="棋盘+零点标定", bg="#fff3e0",
                                         font=("微软雅黑", 9), command=self.run_board_calibration)
        self.btn_board_calib.pack(side=tk.RIGHT, padx=3)

        self.btn_hsv = tk.Button(toolbar, text="HSV参数", bg="#CE93D8",
                                 font=("微软雅黑", 9), command=self.open_hsv_window)
        self.btn_hsv.pack(side=tk.RIGHT, padx=3)

    def _build_camera_area(self, parent):
        """构建相机画面区域：显示实时视频流，包含模式标签和锁定/重扫描控制。
        
        UI组成:
            - 相机画面Canvas (640→缩放后的实时标注帧)
            - 模式标签 (BOARD=蓝色 / END=红色)
            - 蓝色锁定开关 (Checkbutton)
            - 重新扫描蓝色按钮
            - 视差校正开关
        """
        frame = tk.LabelFrame(parent, text="相机画面", bg=Config.UI_COLORS["camera"],
                              font=("微软雅黑", 12, "bold"))
        frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # 相机画布
        self.camera_canvas = tk.Label(frame, text="相机未连接", bg="#bbdefb",
                                      font=("微软雅黑", 14), width=64, height=18)
        self.camera_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 控制栏
        ctrl = tk.Frame(frame, bg=Config.UI_COLORS["camera"])
        ctrl.pack(fill=tk.X, padx=5, pady=5)

        tk.Label(ctrl, text="相机编号", bg=Config.UI_COLORS["camera"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self.camera_idx_var = tk.StringVar(value="0")
        cam_entry = ttk.Entry(ctrl, width=4, textvariable=self.camera_idx_var)
        cam_entry.pack(side=tk.LEFT, padx=3)

        self.btn_cam_open = tk.Button(ctrl, text="打开相机", bg="#90EE90",
                                      font=("微软雅黑", 9), command=self.toggle_camera)
        self.btn_cam_open.pack(side=tk.LEFT, padx=5)

        self.btn_cam_switch = tk.Button(ctrl, text="切换模式", bg="#87CEEB",
                                        font=("微软雅黑", 9), command=self.switch_camera_mode)
        self.btn_cam_switch.pack(side=tk.LEFT, padx=5)

        self.cam_mode_label = tk.Label(ctrl, text="BOARD", bg=Config.UI_COLORS["camera"],
                                       font=("微软雅黑", 10, "bold"), fg="blue")
        self.cam_mode_label.pack(side=tk.LEFT, padx=5)

        # 蓝色圆片：锁定 / 实时 切换
        self.blue_lock_var = tk.BooleanVar(value=True)
        self.blue_lock_cb = tk.Checkbutton(ctrl, text="锁定", variable=self.blue_lock_var,
                                           bg=Config.UI_COLORS["camera"],
                                           font=("微软雅黑", 9),
                                           command=self._on_blue_lock_toggle)
        self.blue_lock_cb.pack(side=tk.LEFT, padx=5)

        self.btn_re_scan = tk.Button(ctrl, text="重新识别", bg="#FFB74D",
                                     font=("微软雅黑", 9), command=self.re_scan_blue)
        self.btn_re_scan.pack(side=tk.LEFT, padx=3)

        # 视差校正开关
        self.parallax_var = tk.BooleanVar(value=True)
        self.parallax_cb = tk.Checkbutton(ctrl, text="视差校正", variable=self.parallax_var,
                                          bg=Config.UI_COLORS["camera"],
                                          font=("微软雅黑", 9),
                                          command=self._on_parallax_toggle)
        self.parallax_cb.pack(side=tk.LEFT, padx=5)

    def _build_serial_area(self, parent):
        frame = tk.LabelFrame(parent, text="串口控制", bg=Config.UI_COLORS["serial"],
                              font=("微软雅黑", 12, "bold"))
        frame.pack(fill=tk.X, pady=5)

        ctrl = tk.Frame(frame, bg=Config.UI_COLORS["serial"])
        ctrl.pack(fill=tk.X, padx=5, pady=5)

        tk.Label(ctrl, text="串口", bg=Config.UI_COLORS["serial"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self.port_combo = ttk.Combobox(ctrl, width=8, state="readonly")
        self.port_combo.pack(side=tk.LEFT, padx=3)

        tk.Label(ctrl, text="波特率", bg=Config.UI_COLORS["serial"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self.baud_combo = ttk.Combobox(ctrl, width=8, state="readonly",
                                       values=Config.BAUD_RATE_LIST)
        self.baud_combo.set(Config.DEFAULT_BAUD)
        self.baud_combo.pack(side=tk.LEFT, padx=3)

        self.btn_refresh = tk.Button(ctrl, text="刷新", bg="#ddd",
                                     font=("微软雅黑", 9), command=self.refresh_ports)
        self.btn_refresh.pack(side=tk.LEFT, padx=3)

        self.btn_serial = tk.Button(ctrl, text="打开串口", bg="#90EE90",
                                    font=("微软雅黑", 9), command=self.toggle_serial)
        self.btn_serial.pack(side=tk.LEFT, padx=3)

        self.serial_status_label = tk.Label(ctrl, text="未连接", bg=Config.UI_COLORS["serial"],
                                            font=("微软雅黑", 9), fg="red")
        self.serial_status_label.pack(side=tk.LEFT, padx=10)

    def _build_board_area(self, parent):
        frame = tk.LabelFrame(parent, text="棋盘状态", bg=Config.UI_COLORS["board"],
                              font=("微软雅黑", 12, "bold"))
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=5, padx=3)

        grid = tk.Frame(frame, bg=Config.UI_COLORS["board"])
        grid.pack(padx=10, pady=10)

        self.board_cells = [[None] * 3 for _ in range(3)]
        for r in range(3):
            for c in range(3):
                cell = tk.Label(grid, bg="#ffe0b2", width=5, height=2,
                                relief=tk.SUNKEN, bd=1, font=("微软雅黑", 16, "bold"))
                cell.grid(row=r, column=c, padx=2, pady=2)
                self.board_cells[r][c] = cell

        self.board_info = tk.Label(frame, text="棋盘状态: --", bg=Config.UI_COLORS["board"],
                                   font=("微软雅黑", 10), justify=tk.CENTER)
        self.board_info.pack(pady=3)

        self.ai_info = tk.Label(frame, text="AI建议: --", bg="#ffcc80",
                                font=("微软雅黑", 10), width=25)
        self.ai_info.pack(pady=5, padx=5, fill=tk.X)

    def _build_robot_area(self, parent):
        frame = tk.LabelFrame(parent, text="机器人操作", bg=Config.UI_COLORS["robot"],
                              font=("微软雅黑", 12, "bold"))
        frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=5, padx=3)

        ctrl = tk.Frame(frame, bg=Config.UI_COLORS["robot"])
        ctrl.pack(padx=8, pady=8, fill=tk.BOTH, expand=True)

        # 先后手
        tk.Label(ctrl, text="先后手选择", bg=Config.UI_COLORS["robot"],
                 font=("微软雅黑", 10)).pack(pady=3)
        self.hand_combo = ttk.Combobox(ctrl, state="readonly",
                                       values=["先手", "后手"])
        self.hand_combo.set("先手")
        self.hand_combo.pack(pady=3, fill=tk.X)

        # 执子颜色
        tk.Label(ctrl, text="机器人执子颜色", bg=Config.UI_COLORS["robot"],
                 font=("微软雅黑", 10)).pack(pady=3)
        self.piece_combo = ttk.Combobox(ctrl, state="readonly",
                                        values=["紫色(1)", "绿色(2)"])
        self.piece_combo.set("紫色(1)")
        self.piece_combo.pack(pady=3, fill=tk.X)

        # AI难度
        tk.Label(ctrl, text="AI难度选择", bg=Config.UI_COLORS["robot"],
                 font=("微软雅黑", 10)).pack(pady=3)
        self.ai_difficulty_combo = ttk.Combobox(ctrl, state="readonly",
                                                values=["新手", "简单", "困难"])
        self.ai_difficulty_combo.set("困难")
        self.ai_difficulty_combo.pack(pady=3, fill=tk.X)

        # 启动按钮
        self.btn_start = tk.Button(ctrl, text="启动机器人", bg="#4CAF50", fg="white",
                                   font=("微软雅黑", 12, "bold"), height=2,
                                   command=self.start_robot)
        self.btn_start.pack(pady=10, fill=tk.X)

        # 停止按钮
        self.btn_stop = tk.Button(ctrl, text="停止机器人", bg="#f44336", fg="white",
                                  font=("微软雅黑", 12, "bold"), height=2,
                                  command=self.stop_robot)
        self.btn_stop.pack(pady=5, fill=tk.X)

        # 调试按钮
        self.btn_debug = tk.Button(ctrl, text="机器人调试窗口", bg="#FF9800",
                                   font=("微软雅黑", 10), command=self.open_debug_window)
        self.btn_debug.pack(pady=5, fill=tk.X)

    def _build_log_area(self, parent):
        frame = tk.LabelFrame(parent, text="日志输出", bg=Config.UI_COLORS["log"],
                              font=("微软雅黑", 12, "bold"))
        frame.pack(fill=tk.BOTH, expand=True, pady=5)

        log_frame = tk.Frame(frame, bg=Config.UI_COLORS["log"])
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        scroll = tk.Scrollbar(log_frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.log_text = tk.Text(log_frame, bg="#e1bee7", font=("Consolas", 10),
                                yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.config(command=self.log_text.yview)

        btn_frame = tk.Frame(frame, bg=Config.UI_COLORS["log"])
        btn_frame.pack(fill=tk.X, padx=5, pady=3)
        self.btn_clear_log = tk.Button(btn_frame, text="清空日志", bg="#ddd",
                                        font=("微软雅黑", 9), command=self.clear_log)
        self.btn_clear_log.pack(side=tk.LEFT, padx=5)

    # ==================== 相机控制 ====================
    def toggle_camera(self):
        """切换相机开关状态。打开时启动后台采集线程 + 30fps UI刷新循环。"""
        if self.vision.camera_running:
            self.vision.stop_camera()
            self.btn_cam_open.config(text="打开相机", bg="#90EE90")
            self.camera_canvas.config(image="", text="相机已关闭")
        else:
            try:
                idx = int(self.camera_idx_var.get())
            except ValueError:
                idx = 0
            if self.vision.start_camera(idx):
                self.btn_cam_open.config(text="关闭相机", bg="#FF6347")
                self._camera_update()  # 启动UI帧刷新循环

    def switch_camera_mode(self):
        """手动切换相机识别模式（board ↔ end）。"""
        new_mode = "end" if self.vision.current_mode == "board" else "board"
        self._set_camera_mode(new_mode)

    def _on_blue_lock_toggle(self):
        """蓝色圆片锁定模式切换回调：
        锁定=首次识别后不再重新检测，实时=每帧重新检测。
        """
        lock = self.blue_lock_var.get()
        self.vision.blue_lock_mode = lock
        if lock:
            self.add_log("蓝色圆片切换为锁定模式（仅首次识别）")
        else:
            self.add_log("蓝色圆片切换为实时识别模式")

    def re_scan_blue(self):
        """手动触发蓝色圆片重新识别：清除锁定标志，下一帧将重新检测。"""
        self.vision._affine_locked = False
        self.vision.last_blue_centroids = None
        self.add_log("已触发蓝色圆片重新识别，下一帧将检测...")

    def _on_parallax_toggle(self):
        """视差校正开关切换回调。"""
        enabled = self.parallax_var.get()
        self.vision.parallax_enabled = enabled
        if enabled:
            self.add_log("视差校正已开启")
        else:
            self.add_log("视差校正已关闭")

    def _camera_update(self):
        """相机画面定时刷新（~30fps）：获取最新帧 → 标注 → 缩放 → 显示到Canvas。
        
        使用root.after(33ms)实现自驱动的循环刷新。
        """
        if not self.vision.camera_running:
            return
        frame = self.vision.get_frame()
        if frame is not None:
            annotated = self.vision.annotate_frame(frame, mode=self.vision.current_mode)
            # 缩放以适配UI（保持宽高比，宽度缩放到~500px）
            h, w = annotated.shape[:2]
            scale = 500 / w
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(annotated, (new_w, new_h))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.camera_canvas.imgtk = imgtk  # 保持引用防止GC回收
            self.camera_canvas.config(image=imgtk, text="")
        self.root.after(33, self._camera_update)  # ~30fps

    # ==================== 串口控制 ====================
    def refresh_ports(self):
        """刷新串口端口列表：枚举系统可用串口，更新下拉框选项。"""
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.port_combo['values'] = ports
        if ports:
            self.port_combo.set(ports[0])
        self.add_log(f"已刷新串口列表，共 {len(ports)} 个端口")

    def toggle_serial(self):
        """切换串口开关状态。"""
        if self.serial_mgr.is_open():
            self.serial_mgr.close()
            self.btn_serial.config(text="打开串口", bg="#90EE90")
            self.serial_status_label.config(text="未连接", fg="red")
        else:
            port = self.port_combo.get()
            if not port:
                messagebox.showwarning("警告", "请选择串口端口")
                return
            baud = int(self.baud_combo.get())
            if self.serial_mgr.open(port, baud):
                self.btn_serial.config(text="关闭串口", bg="#FF6347")
                self.serial_status_label.config(text=f"已连接 ({port})", fg="green")

    # ==================== 标定线程 ====================
    def run_camera_calibration(self):
        """在新线程中启动相机标定过程（避免阻塞UI）。"""
        def _run():
            self.add_log("开始相机标定...")
            ok = CalibrationDialogs.calibrate_camera(self.vision, self.add_log)
            if ok:
                self.vision.load_camera_calib()
                self.add_log("相机标定完成！")
            else:
                self.add_log("相机标定失败或取消")
        threading.Thread(target=_run, daemon=True).start()

    def run_board_calibration(self):
        """在新线程中启动棋盘+零点标定过程。"""
        def _run():
            self.add_log("开始棋盘+零点标定...")
            ok = CalibrationDialogs.calibrate_board(self.vision, self.add_log)
            if ok:
                self.vision.load_board_calib()
                self.init_complete = True
                self.fsm_state = FSMState.CONFIGURED
                self._update_fsm_display()
                self.status_label.config(text="初始化完成", fg="green")
                self.add_log("棋盘+零点标定全部完成！")
            else:
                self.add_log("棋盘标定失败或取消")
        threading.Thread(target=_run, daemon=True).start()

    # ==================== 机器人启动/停止 ====================
    def start_robot(self):
        """启动机器人：验证初始化状态和串口连接，读取UI参数配置，启动FSM线程。
        
        启动前检查:
            - 系统初始化完成（相机标定+棋盘标定+零点标定）
            - 串口已打开
        """
        if not self.init_complete:
            messagebox.showwarning("警告", "系统未完成初始化，请先完成相机标定和棋盘+零点标定")
            return
        if not self.serial_mgr.is_open():
            messagebox.showwarning("警告", "串口未打开，请先打开串口")
            return

        # 读取UI中的机器人配置参数
        hand = self.hand_combo.get()
        piece = self.piece_combo.get()
        difficulty = self.ai_difficulty_combo.get()
        if hand == "先手":
            self.robot_mode = RobotMode.FIRST_HAND
        else:
            self.robot_mode = RobotMode.SECOND_HAND
        if "紫色" in piece:
            self.robot_piece = 1
            self.user_piece = 2
        else:
            self.robot_piece = 2
            self.user_piece = 1

        # 设置AI难度
        diff_map = {"新手": "beginner", "简单": "easy", "困难": "hard"}
        self.ai.difficulty = diff_map.get(difficulty, "hard")

        self.add_log(f"机器人启动: {'先手' if self.robot_mode == RobotMode.FIRST_HAND else '后手'}, "
                     f"执子={'紫色' if self.robot_piece == 1 else '绿色'}, "
                     f"AI难度={difficulty}")
        self.running = True
        self._fsm_thread = threading.Thread(target=self._fsm_loop, daemon=True)
        self._fsm_thread.start()

    def stop_robot(self):
        """停止机器人：设置停止标志，紧急停止所有运动，复位FSM状态。"""
        self.running = False
        self.servo.stop()
        self.serial_mgr.stop_all()
        self.fsm_state = FSMState.IDLE
        self._update_fsm_display()
        self.add_log("机器人已停止")

    # ==================== FSM主循环 ====================
    def _fsm_loop(self):
        """有限状态机主循环 —— 驱动机器人完成完整的对局流程。
        
        流程详解:
            阶段1: 回零 → 确保末端在已知位置
            阶段2: 首次棋盘扫描 → 获取初始棋盘状态
            阶段3 (如果是后手): 等待用户先落子
            阶段4 主循环:
                a. AI计算最佳落子
                b. 从棋盘外找己方棋子
                c. 捡起棋子(PICK)
                d. 移动到目标格放下(PLACE)
                e. 回零后扫描，检查胜负
                f. 等待用户落子
                g. 回零后扫描，检查胜负
                → 循环直到游戏结束
        
        异常安全: try/except包裹整个流程，任何异常都会触发紧急停止
        """
        try:
            # ===== 阶段1：回零 =====
            self._set_fsm(FSMState.HOME)
            self.servo.go_home()
            if not self.running:
                return

            # ===== 阶段2：首次棋盘扫描 =====
            self._set_fsm(FSMState.BOARD_SCAN)
            self.board_state = self._wait_stable_board(5.0)
            self.prev_board_state = self.board_state.copy()
            self._update_board_display()

            # ===== 阶段3 (后手): 等待用户落子 =====
            if self.robot_mode == RobotMode.SECOND_HAND:
                self._set_fsm(FSMState.WAIT_USER)
                if not self._wait_user_move():
                    return

            # ===== 阶段4：主循环 =====
            while self.running:
                # --- AI计算落子 ---
                self._set_fsm(FSMState.AI_CALCULATE)
                self.board_state = self.vision.get_stable_board()
                self._update_board_display()
                self.ai_move = self.ai.get_best_move(self.board_state.copy(), self.robot_piece)

                if self.ai_move is None:
                    self.add_log("棋盘已满或无法决策，游戏结束")
                    self._set_fsm(FSMState.GAME_OVER)
                    break

                ai_row, ai_col = self.ai_move
                self.add_log(f"AI决策: 落子位置 ({ai_row}, {ai_col})")
                self.ai_info.config(text=f"AI决策: ({ai_row},{ai_col})")

                # --- 从棋盘外找己方棋子 ---
                piece_pos = self._find_piece_off_board()
                if piece_pos is None:
                    self.add_log("棋盘外无己方可用棋子，进入等待...")
                    self._set_fsm(FSMState.PAUSED)
                    if not self._wait_for_piece():
                        break
                    continue  # 重新AI决策（棋盘状态可能已变）

                # --- 捡起棋子 ---
                self._set_fsm(FSMState.PICK_PIECE)
                self.add_log(f"移动末端到棋子位置: X={piece_pos[0]:.1f}, Y={piece_pos[1]:.1f}")
                self.servo.move_to_position(piece_pos[0], piece_pos[1])
                if not self.running:
                    break
                self.serial_mgr.suction_on()
                self.add_log("捡起棋子")
                time.sleep(3.0)  # 等待吸盘稳定吸取

                # --- 放下棋子到目标格 ---
                self._set_fsm(FSMState.PLACE_PIECE)
                centers = self.vision.compute_grid_centers()
                target = centers[ai_row][ai_col]
                self.add_log(f"移动末端到目标棋盘格 ({ai_row},{ai_col}): X={target[0]:.1f}, Y={target[1]:.1f}")
                self.servo.move_to_position(target[0], target[1])
                if not self.running:
                    break
                self.serial_mgr.suction_off()
                self.add_log("放下棋子")
                time.sleep(3.0)  # 等待吸盘释放

                # --- 回零后扫描，检查胜负 ---
                self._set_fsm(FSMState.HOME)
                self.servo.go_home()
                if not self.running:
                    break
                if self._check_game_end():
                    break

                # 记录当前棋盘为基准（用户落子后将与此比较）
                self.prev_board_state = self.board_state.copy()

                # --- 等待用户落子 ---
                self._set_fsm(FSMState.WAIT_USER)
                if not self._wait_user_move():
                    break

                # --- 用户落子后回零扫描，检查胜负 ---
                self._set_fsm(FSMState.HOME)
                self.servo.go_home()
                if not self.running:
                    break
                if self._check_game_end():
                    break

            # 游戏结束
            if self.running:
                self._set_fsm(FSMState.GAME_OVER)
                self.servo.go_home()
            self.running = False
            self._set_fsm(FSMState.IDLE)
            self.add_log("流程结束")

        except Exception as e:
            self.add_log(f"FSM异常: {e}")
            self.servo.stop()
            self.serial_mgr.stop_all()
            self.running = False
            self.fsm_state = FSMState.ERROR
            self._update_fsm_display()

    def _check_game_end(self):
        """回零后扫描棋盘，统一判断任一方获胜或棋盘已满（平局）。
        
        Returns:
            bool: 游戏结束返回True（AI获胜/用户获胜/平局）
        """
        self._set_fsm(FSMState.BOARD_SCAN)
        self.board_state = self._wait_stable_board(5.0)
        self._update_board_display()
        if self.ai.check_winner(self.board_state, self.robot_piece):
            self.add_log("AI获胜！游戏结束")
            self._set_fsm(FSMState.GAME_OVER)
            return True
        if self.ai.check_winner(self.board_state, self.user_piece):
            self.add_log("用户获胜！游戏结束")
            self._set_fsm(FSMState.GAME_OVER)
            return True
        if self.ai.is_board_full(self.board_state):
            self.add_log("棋盘已满，平局！游戏结束")
            self._set_fsm(FSMState.GAME_OVER)
            return True
        return False

    def _set_fsm(self, state):
        """设置FSM状态，同时根据状态自动切换相机识别模式。
        
        - BOARD_SCAN/AI_CALCULATE/WAIT_USER → "board"模式（棋盘识别）
        - END_TRACK/PICK_PIECE/PLACE_PIECE → "end"模式（末端追踪）
        - 其他状态保持当前模式不变
        """
        self.fsm_state = state
        if state in (FSMState.BOARD_SCAN, FSMState.AI_CALCULATE, FSMState.WAIT_USER):
            self._set_camera_mode("board")
        elif state in (FSMState.END_TRACK, FSMState.PICK_PIECE, FSMState.PLACE_PIECE):
            self._set_camera_mode("end")
        self.root.after(0, self._update_fsm_display)

    def _set_camera_mode(self, mode):
        """切换相机识别模式并重置稳定性滤波器。
        
        Args:
            mode: "board"(棋盘模式) 或 "end"(末端追踪模式)
        """
        if self.vision.current_mode != mode:
            self.vision.current_mode = mode
            self.vision.last_detected_board = None
            self.vision.stable_counter = 0
            self.vision.last_output_board = None
            label = "BOARD" if mode == "board" else "END"
            color = "blue" if mode == "board" else "red"
            self.root.after(0, lambda: self.cam_mode_label.config(text=label, fg=color))

    def _update_fsm_display(self):
        self.fsm_label.config(text=f"FSM: {self.fsm_state.name}")

    def _update_board_display(self):
        board = self.vision.get_stable_board()
        piece_map = {1: "P", 2: "G", 0: ""}
        colors = {1: "#9C27B0", 2: "#4CAF50", 0: "#ffe0b2"}
        bg_colors = {1: "#E1BEE7", 2: "#C8E6C9", 0: "#ffe0b2"}

        board_str = []
        for r in range(3):
            row_str = []
            for c in range(3):
                val = board[r][c]
                self.board_cells[r][c].config(
                    text=piece_map[val], fg=colors[val], bg=bg_colors[val])
                row_str.append(str(val))
            board_str.append(" ".join(row_str))
        self.board_info.config(text="棋盘: " + " | ".join(board_str))

    def _wait_stable_board(self, timeout=5.0):
        """轮询直到视觉系统产生稳定输出，超时返回当前值"""
        start = time.time()
        while self.running and (time.time() - start) < timeout:
            if self.vision.last_output_board is not None:
                return self.vision.get_stable_board()
            time.sleep(0.2)
        # 超时，返回最后一次获取的值（可能为空棋盘）
        return self.vision.get_stable_board()

    def _wait_for_piece(self, timeout=120.0):
        """等待棋盘外出现己方棋子，超时返回False"""
        start = time.time()
        target_color = "P" if self.robot_piece == 1 else "G"
        self.add_log(f"等待棋盘外出现{target_color}色棋子...")
        while self.running and (time.time() - start) < timeout:
            # 触发棋盘识别更新
            current = self.vision.get_stable_board()
            # 检查是否有自己的棋子
            for color, wx, wy in self.vision.outside_pieces:
                if color == target_color:
                    self.add_log(f"检测到己方棋子: ({wx:.1f}, {wy:.1f})")
                    return True
            time.sleep(0.5)
        self.add_log("等待可用棋子超时")
        return False

    def _remote_control(self):
        """手柄遥控模式：使用PS手柄直接控制机器人末端移动和吸盘操作。
        
        控制映射:
            左摇杆: 控制XY轴移动（速度与摇杆幅度成正比）
            Cross(×): 吸起棋子（边缘触发，避免重复）
            Triangle(△): 放下棋子
            Square(□): 结束遥控模式
        
        结束后自动回零并切回棋盘模式。
        """
        if not self.gamepad.available:
            self.add_log("手柄未连接，无法进入遥控模式")
            return

        self.add_log("进入手柄遥控模式")
        self.add_log("  左摇杆: 移动末端 | Cross: 捡起 | Triangle: 放下 | Square: 结束")
        self._set_camera_mode("end")
        self.serial_mgr.enable_all()
        self.gamepad.clear_just_pressed()

        has_piece = False  # 当前是否持有棋子
        DEAD_ZONE = 0.2

        try:
            while self.running:
                self.gamepad.poll()

                # Square: 结束遥控
                if self.gamepad.just_pressed(GamepadManager.BTN_SQUARE):
                    self.add_log("用户结束遥控操作")
                    break

                # Cross: 捡起棋子
                if self.gamepad.just_pressed(GamepadManager.BTN_CROSS):
                    if not has_piece:
                        self.serial_mgr.suction_on()
                        self.add_log("捡起棋子")
                        has_piece = True
                        time.sleep(0.5)
                    self.gamepad.clear_just_pressed()

                # Triangle: 放下棋子
                if self.gamepad.just_pressed(GamepadManager.BTN_TRIANGLE):
                    if has_piece:
                        self.serial_mgr.suction_off()
                        self.add_log("放下棋子")
                        has_piece = False
                        time.sleep(0.5)
                    self.gamepad.clear_just_pressed()

                # 左摇杆控制移动
                jx, jy = self.gamepad.get_joystick()
                if abs(jx) > DEAD_ZONE:
                    self.serial_mgr.set_direction_x(jx > 0)
                    self.serial_mgr.set_speed_x(int(abs(jx) * Config.MAX_SPEED))
                    self.serial_mgr.start_x()
                else:
                    self.serial_mgr.stop_x()

                if abs(jy) > DEAD_ZONE:
                    # 摇杆上推(jy<0) → Y正方向
                    self.serial_mgr.set_direction_y(jy < 0)
                    self.serial_mgr.set_speed_y(int(abs(jy) * Config.MAX_SPEED))
                    self.serial_mgr.start_y()
                else:
                    self.serial_mgr.stop_y()

                self.gamepad.clear_just_pressed()
                time.sleep(0.05)

        finally:
            if has_piece:
                self.serial_mgr.suction_off()
            self.serial_mgr.stop_all()
            self.add_log("遥控结束，回零中...")
            self.servo.go_home()
            self._set_camera_mode("board")
            self.add_log("已回零")

    def _validate_user_move(self, old_board, new_board):
        """检测用户操作是否合规。
        
        违规检测（四种情况）:
            1. 覆盖：在已有棋子的格子上放置棋子
            2. 多放：一次放置多个棋子
            3. 拿走/移动：移除或改变棋盘上已有棋子位置
            4. 颜色错误：放置了机器人方的棋子颜色
        
        Args:
            old_board: 用户操作前的棋盘状态（3x3矩阵）
            new_board: 用户操作后的棋盘状态（3x3矩阵）
        
        Returns:
            (is_valid, reason): 是否合规, 违规原因描述
        """
        diff = new_board.astype(int) - old_board.astype(int)
        added = []      # 新增的棋子 [(row, col, color), ...]
        removed = []    # 消失的棋子 [(row, col, color), ...]
        modified = []   # 被覆盖的棋子 [(row, col, old_color, new_color), ...]
        
        for r in range(3):
            for c in range(3):
                if diff[r][c] > 0:
                    added.append((r, c, new_board[r][c]))
                elif diff[r][c] < 0:
                    removed.append((r, c, old_board[r][c]))
                if old_board[r][c] != 0 and new_board[r][c] != 0 and old_board[r][c] != new_board[r][c]:
                    modified.append((r, c, old_board[r][c], new_board[r][c]))

        if modified:
            return False, f"违规：覆盖已有棋子 {modified}"
        if len(added) > 1:
            return False, f"违规：一次放置{len(added)}个棋子"
        if removed and not added:
            return False, f"违规：拿走了{len(removed)}个棋子"
        if removed and added:
            return False, f"违规：移动了棋子（拿走{len(removed)}个+放置{len(added)}个）"
        if added:
            _, _, color = added[0]
            if color == self.robot_piece:
                return False, f"违规：放置了机器人方的棋子(颜色{color})"
        return True, ""

    def _wait_user_move(self):
        """等待用户落子阶段：监控棋盘变化，检测用户操作，支持手柄遥控。
        
        行为:
            - 轮询棋盘状态（每0.3s），与prev_board_state比较
            - 检测到变化时调用_validate_user_move验证
            - 违规操作：自动进入PAUSED状态，等待棋盘恢复到基准
            - 合规操作：更新棋盘状态并返回True
            - Circle键：切换到遥控模式（_remote_control）
            - 超时60秒返回False
        
        Returns:
            bool: 用户成功落子返回True，超时或停止返回False
        """
        self.add_log("等待用户落子...")
        self._set_camera_mode("board")
        start = time.time()
        timeout = 60.0
        was_paused = False
        while self.running and (time.time() - start) < timeout:
            # 手柄轮询：检测Circle键进入遥控模式
            self.gamepad.poll()
            if self.gamepad.just_pressed(GamepadManager.BTN_CIRCLE):
                self.gamepad.clear_just_pressed()
                self._set_fsm(FSMState.PAUSED)
                self._remote_control()
                # 遥控结束后，棋盘状态已变化，返回True让主循环重新扫描
                self._set_fsm(FSMState.WAIT_USER)
                self.add_log("遥控操作结束，机器人已回零")
                # 需要重新获取棋盘作为基准
                self._set_camera_mode("board")
                time.sleep(0.5)
                self.board_state = self.vision.get_stable_board()
                self.prev_board_state = self.board_state.copy()
                self._update_board_display()
                return True

            current = self.vision.get_stable_board()
            if not np.array_equal(current, self.prev_board_state):
                is_valid, reason = self._validate_user_move(self.prev_board_state, current)
                if is_valid:
                    self.board_state = current.copy()
                    self.prev_board_state = current.copy()
                    self.add_log("检测到用户已落子")
                    return True
                else:
                    # 违规！暂停等待棋盘恢复
                    if not was_paused:
                        self.add_log(reason)
                        self.fsm_state = FSMState.PAUSED
                        self._update_fsm_display()
                        was_paused = True
                        pause_start = time.time()
                    elif (time.time() - pause_start) > 120.0:
                        self.add_log("违规状态持续超时，停止等待")
                        return False
                    time.sleep(0.3)
                    continue
            # 棋盘未变，如果在暂停态中检查是否恢复到基准
            if was_paused and np.array_equal(current, self.prev_board_state):
                self.add_log("棋盘已恢复正常，继续等待用户落子")
                self.fsm_state = FSMState.WAIT_USER
                self._update_fsm_display()
                was_paused = False
            time.sleep(0.3)
        self.add_log("等待超时或已停止")
        return False

    def _find_piece_off_board(self):
        """从棋盘外棋子中查找机器人自己的棋子（绝不取对方棋子）。
        
        Returns:
            tuple (wx, wy) 或 None: 棋盘外己方棋子的世界坐标
        """
        if not self.vision.outside_pieces:
            return None
        target_color = "P" if self.robot_piece == 1 else "G"
        for color, wx, wy in self.vision.outside_pieces:
            if color == target_color:
                return (wx, wy)
        # 没有自己的棋子，不能取对方的
        self.add_log(f"棋盘外仅有对方棋子，无可用的{target_color}色棋子")
        return None


    # ===================== 调试子窗口 =====================
    def open_hsv_window(self):
        HSVAdjustWindow(self.root, self.vision, self.add_log)

    def open_debug_window(self):
        if not self.init_complete:
            messagebox.showwarning("警告", "请先完成系统初始化")
            return
        if not self.serial_mgr.is_open():
            messagebox.showwarning("警告", "请先打开串口")
            return

        DebugWindow(self.root, self.vision, self.serial_mgr, self.servo, self.add_log, self.gamepad)

    # ===================== 关闭 =====================
    def on_close(self):
        self.running = False
        self.servo.stop()
        if self.serial_mgr.is_open():
            self.serial_mgr.close()
        self.vision.stop_camera()
        self.gamepad.quit()
        self.root.destroy()


# ====================================================================
#                  第十部分：调试子窗口
# ====================================================================

class DebugWindow:
    """机器人调试子窗口 —— 提供底层手动控制和手柄调试界面。
    
    四个功能标签页:
        1. 移动到棋盘格: 一键移动到指定九宫格位置
        2. XY轴控制: 独立控制每个轴的方向和速度
        3. 吸盘/其他: 吸盘控制 + 自定义坐标移动
        4. 手柄调试: 手柄连接状态、摇杆/按钮实时显示 + 遥控功能
    """

    def __init__(self, parent, vision, serial_mgr, servo, log_cb, gamepad=None):
        self.vision = vision
        self.serial = serial_mgr
        self.servo = servo
        self.log = log_cb
        self.gamepad = gamepad
        self._gp_labels = {}  # 手柄UI更新控件引用

        self.win = tk.Toplevel(parent)
        self.win.title("机器人调试控制")
        self.win.geometry("550x600")
        self.win.configure(bg=Config.UI_COLORS["bg"])
        self.win.transient(parent)

        self._build()

    def _build(self):
        # 标题
        tk.Label(self.win, text="机器人调试控制面板", font=("微软雅黑", 14, "bold"),
                 bg=Config.UI_COLORS["bg"]).pack(pady=10)

        nb = ttk.Notebook(self.win)
        nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Tab1: 棋盘格移动
        tab1 = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab1, text="移动到棋盘格")
        self._build_grid_move(tab1)

        # Tab2: 轴控制
        tab2 = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab2, text="XY轴控制")
        self._build_axis_control(tab2)

        # Tab3: 末端吸盘
        tab3 = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab3, text="吸盘/其他")
        self._build_suction(tab3)

        # Tab4: 手柄调试
        tab4 = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab4, text="手柄调试")
        self._build_gamepad_tab(tab4)

    def _build_grid_move(self, parent):
        tk.Label(parent, text="选择目标棋盘格", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 11)).pack(pady=8)

        grid_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        grid_frame.pack(pady=10)

        for r in range(3):
            for c in range(3):
                btn = tk.Button(grid_frame, text=f"({r},{c})", width=8, height=3,
                                bg="#ffe0b2", font=("微软雅黑", 12, "bold"),
                                command=lambda rr=r, cc=c: self._go_grid(rr, cc))
                btn.grid(row=r, column=c, padx=4, pady=4)

        tk.Button(parent, text="回零", bg="#1E90FF", fg="white",
                  font=("微软雅黑", 12, "bold"), width=15, height=2,
                  command=self._go_home).pack(pady=10)

    def _go_grid(self, row, col):
        threading.Thread(target=lambda: self.servo.move_to_grid(row, col), daemon=True).start()

    def _go_home(self):
        threading.Thread(target=self.servo.go_home, daemon=True).start()

    def _build_axis_control(self, parent):
        # X轴
        frame_x = tk.LabelFrame(parent, text="X轴控制", bg=Config.UI_COLORS["bg"],
                                font=("微软雅黑", 10, "bold"))
        frame_x.pack(fill=tk.X, padx=10, pady=5)

        x_ctrl = tk.Frame(frame_x, bg=Config.UI_COLORS["bg"])
        x_ctrl.pack(pady=5)

        tk.Button(x_ctrl, text="正转(FX)", bg="#90EE90", font=("微软雅黑", 9),
                  command=lambda: self._axis_move('X', True)).grid(row=0, column=0, padx=5)
        tk.Button(x_ctrl, text="停止(TX)", bg="#FF6347", font=("微软雅黑", 9),
                  command=lambda: self.serial.send("TX#")).grid(row=0, column=1, padx=5)
        tk.Button(x_ctrl, text="反转(BX)", bg="#FFA500", font=("微软雅黑", 9),
                  command=lambda: self._axis_move('X', False)).grid(row=0, column=2, padx=5)

        tk.Label(frame_x, text="X轴速度:", bg=Config.UI_COLORS["bg"]).pack()
        self.x_speed = tk.Scale(frame_x, from_=0, to=Config.MAX_SPEED, orient=tk.HORIZONTAL,
                                bg=Config.UI_COLORS["bg"])
        self.x_speed.set(Config.DEFAULT_SPEED)
        self.x_speed.pack(fill=tk.X, padx=5)

        tk.Button(frame_x, text="应用X速度", command=lambda: self.serial.set_speed_x(self.x_speed.get())).pack(pady=3)

        # Y轴
        frame_y = tk.LabelFrame(parent, text="Y轴控制", bg=Config.UI_COLORS["bg"],
                                font=("微软雅黑", 10, "bold"))
        frame_y.pack(fill=tk.X, padx=10, pady=5)

        y_ctrl = tk.Frame(frame_y, bg=Config.UI_COLORS["bg"])
        y_ctrl.pack(pady=5)

        tk.Button(y_ctrl, text="正转(FY)", bg="#90EE90", font=("微软雅黑", 9),
                  command=lambda: self._axis_move('Y', True)).grid(row=0, column=0, padx=5)
        tk.Button(y_ctrl, text="停止(TY)", bg="#FF6347", font=("微软雅黑", 9),
                  command=lambda: self.serial.send("TY#")).grid(row=0, column=1, padx=5)
        tk.Button(y_ctrl, text="反转(BY)", bg="#FFA500", font=("微软雅黑", 9),
                  command=lambda: self._axis_move('Y', False)).grid(row=0, column=2, padx=5)

        tk.Label(frame_y, text="Y轴速度:", bg=Config.UI_COLORS["bg"]).pack()
        self.y_speed = tk.Scale(frame_y, from_=0, to=Config.MAX_SPEED, orient=tk.HORIZONTAL,
                                bg=Config.UI_COLORS["bg"])
        self.y_speed.set(Config.DEFAULT_SPEED)
        self.y_speed.pack(fill=tk.X, padx=5)

        tk.Button(frame_y, text="应用Y速度", command=lambda: self.serial.set_speed_y(self.y_speed.get())).pack(pady=3)

        # 使能/失能
        en_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        en_frame.pack(pady=10)
        tk.Button(en_frame, text="全部使能", bg="#BBDEFB", font=("微软雅黑", 10),
                  command=self.serial.enable_all).pack(side=tk.LEFT, padx=5)
        tk.Button(en_frame, text="全部失能", bg="#FFCDD2", font=("微软雅黑", 10),
                  command=self.serial.disable_all).pack(side=tk.LEFT, padx=5)

    def _axis_move(self, axis, forward):
        speed_val = self.x_speed.get() if axis == 'X' else self.y_speed.get()
        speed = max(0, min(Config.MAX_SPEED, speed_val))
        if axis == 'X':
            self.serial.stop_x()
            time.sleep(0.02)
            self.serial.set_direction_x(forward)
            self.serial.set_speed_x(speed)
            self.serial.start_x()
        else:
            self.serial.stop_y()
            time.sleep(0.02)
            self.serial.set_direction_y(forward)
            self.serial.set_speed_y(speed)
            self.serial.start_y()

    def _build_suction(self, parent):
        tk.Label(parent, text="末端执行器控制", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 11)).pack(pady=15)

        btn_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="吸起 (PU#)", bg="#4CAF50", fg="white",
                  font=("微软雅黑", 12, "bold"), width=15, height=2,
                  command=self.serial.suction_on).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="放下 (PD#)", bg="#f44336", fg="white",
                  font=("微软雅黑", 12, "bold"), width=15, height=2,
                  command=self.serial.suction_off).pack(side=tk.LEFT, padx=10)

        # 自定义目标位置
        tk.Label(parent, text="移动到指定位置 (世界坐标 mm)", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 11)).pack(pady=(20, 5))

        pos_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        pos_frame.pack(pady=5)

        tk.Label(pos_frame, text="X:", bg=Config.UI_COLORS["bg"]).grid(row=0, column=0)
        self.target_x = ttk.Entry(pos_frame, width=10)
        self.target_x.grid(row=0, column=1, padx=5)
        self.target_x.insert(0, "0.0")

        tk.Label(pos_frame, text="Y:", bg=Config.UI_COLORS["bg"]).grid(row=0, column=2)
        self.target_y = ttk.Entry(pos_frame, width=10)
        self.target_y.grid(row=0, column=3, padx=5)
        self.target_y.insert(0, "0.0")

        tk.Button(pos_frame, text="移动", bg="#2196F3", fg="white",
                  font=("微软雅黑", 10), command=self._go_target).grid(row=0, column=4, padx=10)

    def _go_target(self):
        try:
            tx = float(self.target_x.get())
            ty = float(self.target_y.get())
            threading.Thread(target=lambda: self.servo.move_to_position(tx, ty), daemon=True).start()
        except ValueError:
            self.log("错误：请输入有效的坐标数值")

    # ===================== 手柄调试 =====================

    def _build_gamepad_tab(self, parent):
        # 连接状态
        status_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        status_frame.pack(fill=tk.X, padx=10, pady=8)

        tk.Label(status_frame, text="连接状态:", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self._gp_labels["status"] = tk.Label(status_frame, text="检测中...", fg="orange",
                                             bg=Config.UI_COLORS["bg"], font=("微软雅黑", 10, "bold"))
        self._gp_labels["status"].pack(side=tk.LEFT, padx=5)

        self._gp_labels["name"] = tk.Label(status_frame, text="", bg=Config.UI_COLORS["bg"],
                                           font=("微软雅黑", 9), fg="#555")
        self._gp_labels["name"].pack(side=tk.LEFT, padx=10)

        # 遥控开关
        self._gp_control_enabled = tk.BooleanVar(value=False)
        tk.Checkbutton(status_frame, text="启用遥控", variable=self._gp_control_enabled,
                       bg=Config.UI_COLORS["bg"], font=("微软雅黑", 9, "bold"),
                       command=self._on_gp_toggle).pack(side=tk.RIGHT, padx=10)

        # 速度调节
        speed_frame = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        speed_frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(speed_frame, text="遥控速度:", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self._gp_speed = tk.Scale(speed_frame, from_=100, to=Config.MAX_SPEED,
                                  orient=tk.HORIZONTAL, bg=Config.UI_COLORS["bg"],
                                  length=300)
        self._gp_speed.set(Config.DEFAULT_SPEED)
        self._gp_speed.pack(side=tk.LEFT, padx=5)

        # 摇杆显示
        joy_frame = tk.LabelFrame(parent, text="左摇杆", bg=Config.UI_COLORS["bg"],
                                  font=("微软雅黑", 10, "bold"))
        joy_frame.pack(fill=tk.X, padx=10, pady=4)

        row1 = tk.Frame(joy_frame, bg=Config.UI_COLORS["bg"])
        row1.pack(fill=tk.X, padx=10, pady=3)
        tk.Label(row1, text="X:", bg=Config.UI_COLORS["bg"], font=("微软雅黑", 10),
                 width=3).pack(side=tk.LEFT)
        self._gp_labels["joy_x"] = tk.Label(row1, text="0.00", bg="white",
                                            font=("微软雅黑", 10), width=8, relief=tk.SUNKEN)
        self._gp_labels["joy_x"].pack(side=tk.LEFT, padx=5)

        tk.Label(row1, text="Y:", bg=Config.UI_COLORS["bg"], font=("微软雅黑", 10),
                 width=3).pack(side=tk.LEFT, padx=(15, 0))
        self._gp_labels["joy_y"] = tk.Label(row1, text="0.00", bg="white",
                                            font=("微软雅黑", 10), width=8, relief=tk.SUNKEN)
        self._gp_labels["joy_y"].pack(side=tk.LEFT, padx=5)

        # 模拟摇杆十字
        self._gp_labels["joy_canvas"] = tk.Canvas(joy_frame, width=120, height=120,
                                                  bg="#1a1a1a", highlightthickness=1,
                                                  highlightbackground="#555")
        self._gp_labels["joy_canvas"].pack(pady=5)
        c = self._gp_labels["joy_canvas"]
        c.create_line(60, 10, 60, 110, fill="#444")
        c.create_line(10, 60, 110, 60, fill="#444")
        self._gp_labels["joy_dot"] = c.create_oval(54, 54, 66, 66, fill="#00FF00", outline="")

        # 按钮显示
        btn_frame = tk.LabelFrame(parent, text="按钮状态", bg=Config.UI_COLORS["bg"],
                                  font=("微软雅黑", 10, "bold"))
        btn_frame.pack(fill=tk.X, padx=10, pady=4)

        btn_map = [
            ("Cross\n吸", "gp_cross"), ("Circle", "gp_circle"),
            ("Square", "gp_square"), ("Triangle\n放", "gp_triangle"),
        ]

        for i, (label, key) in enumerate(btn_map):
            lbl = tk.Label(btn_frame, text=label, bg="#333", fg="white",
                           font=("微软雅黑", 9), width=10, relief=tk.RAISED)
            lbl.grid(row=0, column=i, padx=4, pady=5)
            self._gp_labels[key] = lbl

        # 提示
        tk.Label(parent, text="启用遥控后: 摇杆=移动 | Cross=吸 | Triangle=放",
                 bg=Config.UI_COLORS["bg"], font=("微软雅黑", 8), fg="#888").pack(pady=5)

        self._gp_control_active = False
        self._gp_polling = True
        threading.Thread(target=self._gamepad_poll_loop, daemon=True).start()
        self.win.protocol("WM_DELETE_WINDOW", self._on_debug_close)

    def _on_gp_toggle(self):
        """遥控开关切换"""
        if self._gp_control_enabled.get():
            self.log("手柄遥控已启用")
            self.serial.enable_all()
        else:
            self.log("手柄遥控已停用")
            self.serial.stop_all()

    def _gamepad_poll_loop(self):
        """后台轮询手柄状态并更新UI + 遥控控制"""
        btn_ids = {
            GamepadManager.BTN_CROSS: "gp_cross",
            GamepadManager.BTN_CIRCLE: "gp_circle",
            GamepadManager.BTN_SQUARE: "gp_square",
            GamepadManager.BTN_TRIANGLE: "gp_triangle",
        }

        DEAD_ZONE = 0.2
        has_piece = False

        while self._gp_polling:
            try:
                if self.gamepad and self.gamepad.available:
                    self.win.after(0, lambda: self._gp_labels["status"].config(
                        text="已连接", fg="green"))
                    self.win.after(0, lambda: self._gp_labels["name"].config(
                        text=self.gamepad.controller.get_name()))
                else:
                    self.win.after(0, lambda: self._gp_labels["status"].config(
                        text="未连接", fg="red"))
                    self.win.after(0, lambda: self._gp_labels["name"].config(text=""))
                    time.sleep(0.3)
                    continue

                self.gamepad.poll()
                jx, jy = self.gamepad.get_joystick()

                # 更新摇杆数值
                self.win.after(0, lambda: self._gp_labels["joy_x"].config(
                    text=f"{jx:.2f}"))
                self.win.after(0, lambda: self._gp_labels["joy_y"].config(
                    text=f"{jy:.2f}"))

                # 更新摇杆圆点
                dx = int(jx * 50)
                dy = int(-jy * 50)
                self.win.after(0, lambda d=dx, dy=dy:
                               self._gp_labels["joy_canvas"].coords(
                                   self._gp_labels["joy_dot"],
                                   54 + d, 54 + dy, 66 + d, 66 + dy))

                # 更新按钮高亮
                for btn_id, key in btn_ids.items():
                    pressed = self.gamepad.is_pressed(btn_id)
                    bg = "#00AA00" if pressed else "#333"
                    fg = "black" if pressed else "white"
                    self.win.after(0, lambda k=key, b=bg, f=fg:
                                   self._gp_labels[k].config(bg=b, fg=f))

                # === 遥控控制逻辑 ===
                if self._gp_control_enabled.get():
                    # Cross: 捡起棋子（边缘触发，避免重复吸气）
                    if self.gamepad.just_pressed(GamepadManager.BTN_CROSS):
                        if not has_piece:
                            self.serial.suction_on()
                            self.log("手柄: 捡起棋子")
                            has_piece = True

                    # Triangle: 放下棋子
                    if self.gamepad.just_pressed(GamepadManager.BTN_TRIANGLE):
                        if has_piece:
                            self.serial.suction_off()
                            self.log("手柄: 放下棋子")
                            has_piece = False

                    # 左摇杆控制移动
                    speed_val = self._gp_speed.get()
                    if abs(jx) > DEAD_ZONE:
                        self.serial.set_direction_x(jx < 0)
                        self.serial.set_speed_x(int(abs(jx) * speed_val))
                        self.serial.start_x()
                    else:
                        self.serial.stop_x()

                    if abs(jy) > DEAD_ZONE:
                        self.serial.set_direction_y(jy < 0)
                        self.serial.set_speed_y(int(abs(jy) * speed_val))
                        self.serial.start_y()
                    else:
                        self.serial.stop_y()

                self.gamepad.clear_just_pressed()
                time.sleep(0.05)
            except Exception:
                time.sleep(0.3)

    def _on_debug_close(self):
        self._gp_polling = False
        self.serial.stop_all()
        self.win.destroy()



# ====================================================================
#                  第十一部分：HSV参数调节窗口
# ====================================================================

class HSVAdjustWindow:
    """HSV参数统一调节窗口 —— 实时预览各颜色检测效果的交互式调参工具。
    
    功能:
        - 按颜色分类（蓝/红/绿/紫）独立调节HSV阈值范围
        - 实时预览：拖动滑块即时生效，显示原始画面 + 检测蒙版
        - 检测计数：实时显示当前参数下检测到的目标数量
        - 持久化：支持保存到JSON文件 / 从文件加载 / 恢复默认值
        
    设计说明:
        滑块修改即时写入Config.HSV，由预览循环（~15fps）自动刷新。
        所有颜色共用同一预览区，通过单选按钮/标签页切换。
    """

    def __init__(self, parent, vision, log_cb):
        self.vision = vision   # VisionSystem 引用，用于取相机帧
        self.log = log_cb
        self._previewing = True
        self._active_color = "blue"  # 当前预览的color key

        self.win = tk.Toplevel(parent)
        self.win.title("HSV参数调节 - 实时预览")
        self.win.geometry("1050x700")
        self.win.configure(bg=Config.UI_COLORS["bg"])
        self.win.transient(parent)
        self.win.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build()
        self._load_current_values()
        self._start_preview()

    # ===================== UI布局 =====================
    def _build(self):
        tk.Label(self.win, text="HSV参数统一调节 - 实时预览", font=("微软雅黑", 14, "bold"),
                 bg=Config.UI_COLORS["bg"]).pack(pady=5)

        # 上方：主容器 (左右)
        main = tk.Frame(self.win, bg=Config.UI_COLORS["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=2)

        # ---- 左侧预览区 ----
        preview = tk.Frame(main, bg=Config.UI_COLORS["bg"])
        preview.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        # 颜色选择
        sel_frame = tk.Frame(preview, bg=Config.UI_COLORS["bg"])
        sel_frame.pack(fill=tk.X, pady=3)
        tk.Label(sel_frame, text="预览颜色:", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 10)).pack(side=tk.LEFT, padx=3)
        self._color_var = tk.StringVar(value="blue")
        colors = [("蓝", "blue"), ("红", "red"), ("绿", "green"), ("紫", "purple")]
        for txt, val in colors:
            tk.Radiobutton(sel_frame, text=txt, variable=self._color_var, value=val,
                           bg=Config.UI_COLORS["bg"], font=("微软雅黑", 9),
                           command=self._on_color_change).pack(side=tk.LEFT, padx=3)

        # 原图
        tk.Label(preview, text="相机画面", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 9)).pack()
        self._img_canvas = tk.Label(preview, bg="#222", text="等待画面...",
                                    font=("微软雅黑", 11), fg="white",
                                    width=42, height=12)
        self._img_canvas.pack(fill=tk.BOTH, expand=True, padx=3, pady=2)

        # 蒙版
        tk.Label(preview, text="检测蒙版 (Mask)", bg=Config.UI_COLORS["bg"],
                 font=("微软雅黑", 9)).pack()
        self._mask_canvas = tk.Label(preview, bg="#333", text="等待画面...",
                                     font=("微软雅黑", 11), fg="white",
                                     width=42, height=12)
        self._mask_canvas.pack(fill=tk.BOTH, expand=True, padx=3, pady=2)

        # ---- 右侧滑块区 (Notebook) ----
        right = tk.Frame(main, bg=Config.UI_COLORS["bg"])
        right.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))

        nb = ttk.Notebook(right, width=420, height=450)
        nb.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        self._notebook = nb

        tab_blue = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab_blue, text="蓝色(标定)")
        self._build_color_tab(tab_blue, "blue", "blue_")

        tab_red = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab_red, text="红色(末端)")
        self._build_red_tab(tab_red)

        tab_green = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab_green, text="绿色(棋子)")
        self._build_color_tab(tab_green, "green", "green_")

        tab_purple = tk.Frame(nb, bg=Config.UI_COLORS["bg"])
        nb.add(tab_purple, text="紫色(棋子)")
        self._build_color_tab(tab_purple, "purple", "purple_")

        # Tab切换也触发更新
        nb.bind("<<NotebookTabChanged>>", lambda e: self._on_tab_change())

        # ---- 底部按钮 ----
        btn_frame = tk.Frame(self.win, bg=Config.UI_COLORS["bg"])
        btn_frame.pack(fill=tk.X, padx=10, pady=8)

        tk.Button(btn_frame, text="保存HSV到文件", bg="#4CAF50", fg="white",
                  font=("微软雅黑", 11, "bold"), width=16, height=2,
                  command=self._on_save).pack(side=tk.LEFT, padx=8)
        tk.Button(btn_frame, text="从文件加载HSV", bg="#2196F3", fg="white",
                  font=("微软雅黑", 11, "bold"), width=16, height=2,
                  command=self._on_load).pack(side=tk.LEFT, padx=8)
        tk.Button(btn_frame, text="恢复默认值", bg="#FF9800",
                  font=("微软雅黑", 11), width=14, height=2,
                  command=self._on_reset).pack(side=tk.LEFT, padx=8)

        self._hint_label = tk.Label(btn_frame, text="拖动滑块即时生效 | 点击预览颜色切换", bg=Config.UI_COLORS["bg"],
                                    font=("微软雅黑", 9), fg="#888")
        self._hint_label.pack(side=tk.RIGHT, padx=10)

    # ===================== Tab构建 =====================
    def _build_color_tab(self, parent, label, key_prefix):
        frame = tk.LabelFrame(parent, text=f"{label}颜色范围", bg=Config.UI_COLORS["bg"],
                              font=("微软雅黑", 10, "bold"))
        frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        lower_frame = tk.LabelFrame(frame, text="下限 (Lower)", bg=Config.UI_COLORS["bg"])
        lower_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        upper_frame = tk.LabelFrame(frame, text="上限 (Upper)", bg=Config.UI_COLORS["bg"])
        upper_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        cb = self._on_slider_change
        self.__dict__[f"_{key_prefix}H_low"]  = self._add_slider(lower_frame, "H", 0, 179, cb)
        self.__dict__[f"_{key_prefix}S_low"]  = self._add_slider(lower_frame, "S", 0, 255, cb)
        self.__dict__[f"_{key_prefix}V_low"]  = self._add_slider(lower_frame, "V", 0, 255, cb)
        self.__dict__[f"_{key_prefix}H_high"] = self._add_slider(upper_frame, "H", 0, 179, cb)
        self.__dict__[f"_{key_prefix}S_high"] = self._add_slider(upper_frame, "S", 0, 255, cb)
        self.__dict__[f"_{key_prefix}V_high"] = self._add_slider(upper_frame, "V", 0, 255, cb)

    def _build_red_tab(self, parent):
        cb = self._on_slider_change
        for i, label in [(1, "红色范围1 (H: 0~10)"), (2, "红色范围2 (H: 160~179)")]:
            f = tk.LabelFrame(parent, text=label, bg=Config.UI_COLORS["bg"],
                              font=("微软雅黑", 10, "bold"))
            f.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)

            lf = tk.LabelFrame(f, text=f"Lower{i}", bg=Config.UI_COLORS["bg"])
            lf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3, pady=3)
            uf = tk.LabelFrame(f, text=f"Upper{i}", bg=Config.UI_COLORS["bg"])
            uf.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=3, pady=3)

            self.__dict__[f"_red_H_low{i}"] = self._add_slider(lf, "H", 0, 179, cb)
            self.__dict__[f"_red_S_low{i}"] = self._add_slider(lf, "S", 0, 255, cb)
            self.__dict__[f"_red_V_low{i}"] = self._add_slider(lf, "V", 0, 255, cb)
            self.__dict__[f"_red_H_high{i}"] = self._add_slider(uf, "H", 0, 179, cb)
            self.__dict__[f"_red_S_high{i}"] = self._add_slider(uf, "S", 0, 255, cb)
            self.__dict__[f"_red_V_high{i}"] = self._add_slider(uf, "V", 0, 255, cb)

    def _add_slider(self, parent, name, min_val, max_val, change_cb=None):
        f = tk.Frame(parent, bg=Config.UI_COLORS["bg"])
        f.pack(fill=tk.X, padx=2, pady=2)
        tk.Label(f, text=f"{name}:", bg=Config.UI_COLORS["bg"], width=3).pack(side=tk.LEFT)
        val_label = tk.Label(f, text="0", bg=Config.UI_COLORS["bg"], width=4, fg="blue")
        val_label.pack(side=tk.RIGHT)

        def on_change(v, lbl=val_label, cb=change_cb):
            lbl.config(text=v)
            if cb:
                cb()

        s = tk.Scale(f, from_=min_val, to=max_val, orient=tk.HORIZONTAL,
                     bg=Config.UI_COLORS["bg"], length=160, showvalue=False,
                     command=on_change)
        s.pack(side=tk.LEFT, fill=tk.X, expand=True)
        s.val_label = val_label
        return s

    # ===================== 事件回调 =====================
    def _on_slider_change(self, *_):
        """任意滑块拖动后：即时写入Config.HSV，由预览循环自动刷新"""
        self._apply_to_config()

    def _on_color_change(self):
        self._active_color = self._color_var.get()

    def _on_tab_change(self):
        idx = self._notebook.index(self._notebook.select())
        color_map = {0: "blue", 1: "red", 2: "green", 3: "purple"}
        self._color_var.set(color_map.get(idx, "blue"))
        self._active_color = self._color_var.get()

    def _on_close(self):
        self._previewing = False
        self.win.destroy()

    # ===================== 实时预览循环 =====================
    def _start_preview(self):
        if not self._previewing:
            return
        self._update_preview()
        self.win.after(66, self._start_preview)  # ~15fps

    def _update_preview(self):
        """取相机帧，用当前HSV做检测，刷新两个Canvas"""
        if not self._previewing or self.vision is None:
            return
        frame = self.vision.get_frame()
        if frame is None:
            return
        try:
            # 尺寸：显示区宽约420px，高230px
            img_w, img_h = 420, 230
            f_copy = frame.copy()

            color = self._active_color
            mask = None
            centroids = []
            annotated = cv2.resize(f_copy, (img_w, img_h))

            # 生成当前颜色的蒙版
            if color == "red":
                lower = [Config.HSV["red_lower1"], Config.HSV["red_lower2"]]
                upper = [Config.HSV["red_upper1"], Config.HSV["red_upper2"]]
                centroids, mask = self.vision.detect_circle_centroid(
                    f_copy, lower, upper, is_red=True)
                for cx, cy in centroids:
                    # scale to preview
                    sx = int(cx * img_w / f_copy.shape[1])
                    sy = int(cy * img_h / f_copy.shape[0])
                    cv2.circle(annotated, (sx, sy), 8, (0, 0, 255), 2)
            elif color == "blue":
                centroids, mask = self.vision.detect_circle_centroid(
                    f_copy, Config.HSV["blue_lower"], Config.HSV["blue_upper"])
                for cx, cy in centroids:
                    sx = int(cx * img_w / f_copy.shape[1])
                    sy = int(cy * img_h / f_copy.shape[0])
                    cv2.circle(annotated, (sx, sy), 8, (255, 0, 0), 2)
            elif color == "green":
                centroids, mask = self.vision.detect_circle_centroid(
                    f_copy, Config.HSV["green_lower"], Config.HSV["green_upper"])
                for cx, cy in centroids:
                    sx = int(cx * img_w / f_copy.shape[1])
                    sy = int(cy * img_h / f_copy.shape[0])
                    cv2.circle(annotated, (sx, sy), 8, (0, 255, 0), 2)
            elif color == "purple":
                centroids, mask = self.vision.detect_circle_centroid(
                    f_copy, Config.HSV["purple_lower"], Config.HSV["purple_upper"])
                for cx, cy in centroids:
                    sx = int(cx * img_w / f_copy.shape[1])
                    sy = int(cy * img_h / f_copy.shape[0])
                    cv2.circle(annotated, (sx, sy), 8, (128, 0, 128), 2)

            count = len(centroids)
            cv2.putText(annotated, f"Detected: {count}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # 转换为Tkinter图像
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self._img_canvas.imgtk = imgtk
            self._img_canvas.config(image=imgtk, text="")

            # 蒙版显示
            if mask is not None:
                mask_resized = cv2.resize(mask, (img_w, img_h))
                mask_rgb = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2RGB)
                mi = Image.fromarray(mask_rgb)
                mitk = ImageTk.PhotoImage(image=mi)
                self._mask_canvas.imgtk = mitk
                self._mask_canvas.config(image=mitk, text="")
            else:
                blank = np.zeros((img_h, img_w, 3), dtype=np.uint8)
                cv2.putText(blank, "No Mask", (img_w//2-40, img_h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 1)
                bi = Image.fromarray(blank)
                bitk = ImageTk.PhotoImage(image=bi)
                self._mask_canvas.imgtk = bitk
                self._mask_canvas.config(image=bitk, text="")
        except Exception as e:
            pass  # 静默处理，避免UI线程崩溃

    # ===================== 加载/写入 =====================
    def _load_current_values(self):
        """从Config.HSV加载当前值到各滑块"""
        for key_prefix in ("blue_", "green_", "purple_"):
            lower = Config.HSV[f"{key_prefix}lower"]
            upper = Config.HSV[f"{key_prefix}upper"]
            for ch, idx in [("H", 0), ("S", 1), ("V", 2)]:
                for suffix in ("_low", "_high"):
                    s = self.__dict__.get(f"_{key_prefix}{ch}{suffix}")
                    if s:
                        val = int(lower[idx]) if suffix == "_low" else int(upper[idx])
                        s.set(val)
                        s.val_label.config(text=str(val))

        for suffix in ("1", "2"):
            lower = Config.HSV[f"red_lower{suffix}"]
            upper = Config.HSV[f"red_upper{suffix}"]
            for ch, idx in [("H", 0), ("S", 1), ("V", 2)]:
                for sf in ("_low", "_high"):
                    s = self.__dict__.get(f"_red_{ch}{sf}{suffix}")
                    if s:
                        val = int(lower[idx]) if sf == "_low" else int(upper[idx])
                        s.set(val)
                        s.val_label.config(text=str(val))

    def _apply_to_config(self):
        """读取滑块值并写入Config.HSV"""
        for key_prefix in ("blue_", "green_", "purple_"):
            low = [int(self.__dict__[f"_{key_prefix}{ch}_low"].get()) for ch in ("H", "S", "V")]
            high = [int(self.__dict__[f"_{key_prefix}{ch}_high"].get()) for ch in ("H", "S", "V")]
            Config.HSV[f"{key_prefix}lower"] = np.array(low)
            Config.HSV[f"{key_prefix}upper"] = np.array(high)

        for suffix in ("1", "2"):
            low = [int(self.__dict__[f"_red_{ch}_low{suffix}"].get()) for ch in ("H", "S", "V")]
            high = [int(self.__dict__[f"_red_{ch}_high{suffix}"].get()) for ch in ("H", "S", "V")]
            Config.HSV[f"red_lower{suffix}"] = np.array(low)
            Config.HSV[f"red_upper{suffix}"] = np.array(high)

    def _on_save(self):
        self._apply_to_config()
        Config.save_hsv()
        self.log(f"HSV参数已保存到 {Config.HSV_CONFIG_PATH}")
        messagebox.showinfo("保存成功", f"HSV参数已保存到:\n{Config.HSV_CONFIG_PATH}")

    def _on_load(self):
        if not os.path.exists(Config.HSV_CONFIG_PATH):
            messagebox.showwarning("未找到", f"未找到配置文件:\n{Config.HSV_CONFIG_PATH}")
            return
        Config.load_hsv()
        self._load_current_values()
        self.log(f"HSV参数已从 {Config.HSV_CONFIG_PATH} 加载")
        messagebox.showinfo("加载成功", "HSV参数已加载")

    def _on_reset(self):
        defaults = {
            "blue_lower":  [29, 64, 50],   "blue_upper":  [155, 226, 255],
            "red_lower1":  [0, 100, 50],   "red_upper1":  [10, 255, 255],
            "red_lower2":  [160, 100, 50], "red_upper2":  [179, 255, 255],
            "green_lower": [40, 50, 50],   "green_upper": [80, 255, 255],
            "purple_lower":[125, 50, 50],  "purple_upper":[165, 255, 255],
        }
        for k, v in defaults.items():
            Config.HSV[k] = np.array(v)
        self._load_current_values()
        self.log("HSV参数已恢复默认值")
        messagebox.showinfo("已恢复", "HSV参数已恢复为默认值（未保存到文件）")


# ====================================================================
#                  第十二部分：程序入口
# ====================================================================

if __name__ == "__main__":
    # 创建Tkinter根窗口，启动TTTrobotApp主应用
    # 进入Tkinter主事件循环 (阻塞，直到窗口关闭)
    root = tk.Tk()
    app = TTTrobotApp(root)
    root.mainloop()