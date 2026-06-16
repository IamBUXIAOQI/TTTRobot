'''
曹哲 —— 相机模型学习 —— 2025.5.16创建
第一版 相机标定 2025.5.16
第二版 图块识别 2025.5.24
第三版 霍夫识别 2025.5.26
第四版 加注释，规范变量名
'''
'''
    曹哲 机电一体化实验 2026.4.28修改
        2026.4.27 加入执行器识别逻辑
        2026.4.28 加入自动识别坐标轴标定点
        2026.4.29 AI自动加注释
        2026.4.29 AI完成实时坐标轴检测标定（未验证）    注：已初步验证并修改BUG（多个蓝色点识别会绘制多个坐标轴，已修正）
                                                 注：发现AI把我注释整没了，cnmAI，注释参考老版
'''


"""
井字棋棋盘
作者：BUXIAQQI 2026.5.10重构整合，包含三个功能，方法如下
功能：
1. 相机标定模式：棋盘格标定相机内参
2. 棋盘标定模式：利用三个蓝色圆片建立坐标系，鼠标点击中间格子四角生成3x3网格
3. 末端识别模式：检测红色圆片并输出世界坐标
4. 棋盘识别模式：检测绿色/紫色棋子，输出棋盘状态矩阵（稳定0.5秒后输出）
   - 运行时可实时按 't' 键在末端识别和棋盘识别之间切换
   - 按 'q' 退出
"""

import cv2
import numpy as np
import os
import pickle
import time

# ================== 全局配置 ==================
CAMERA_INDEX = 0 # 相机索引，0表示默认相机
FRAME_WIDTH = 1280 # 视频帧宽度
FRAME_HEIGHT = 720 # 视频帧高度
CALIB_SAVE_PATH = "camera_calib_params.npz" # 相机标定参数保存路径
BOARD_CALIB_SAVE_PATH = "board_grid_calib.pkl" # 棋盘标定参数保存路径
GRID_CENTERS_SAVE_PATH = "grid_centers.txt"   # 棋盘格中心点保存路径
CHESSBOARD_CORNER_SIZE = (8, 5) # 棋盘格角点数量
SQUARE_SIZE_MM = 27 * 27 # 棋盘格大小（单位：毫米） * 27
MIN_CALIB_IMAGES = 15 # 最小标定图像数量，用于计算相机内参和畸变系数

# 圆片检测参数
MIN_AREA = 50 # 最小面积阈值，用于过滤小圆
MAX_AREA = 10000  # 最大面积阈值
MIN_CIRCULARITY = 0.7 # 最小圆形度阈值，用于过滤非圆形圆

# 三个蓝色标定点在世界坐标系中的坐标（单位：mm）
WORLD_POINTS = np.float32([
    [0, 0],
    [95, 0],
    [0, 141]
])

# 终端输出频率控制（末端识别用）
COORD_PRINT_FPS = 2.0 # 2秒输出一次坐标

# 棋盘状态输出稳定性（0.5秒，假设30fps）
STABLE_FRAMES = 20 # 稳定帧数阈值，用于判断棋盘状态是否稳定

# ================== 全局变量 ==================
affine_matrix = None            # 像素->世界坐标仿射矩阵
camera_mtx = None               # 相机内参矩阵
camera_dist = None              # 相机畸变系数
mapx = None                     # 像素->世界坐标映射表X
mapy = None                     # 像素->世界坐标映射表Y
grid_cells = None               # 3x3棋盘格子世界坐标范围

# 实时模式切换
current_mode = "end"            # "end" 或 "board"，用于切换识别模式

# 棋盘识别专用变量
last_detected_board = None # 上一帧检测到的棋盘状态矩阵
stable_counter = 0 # 稳定帧数计数器
last_output_board = None # 上一帧输出的棋盘状态矩阵

# 末端识别专用变量
last_print_time = 0 # 上一帧输出的时间


def nothing(x):
    """空函数，用于占位"""
    pass


def determine_axes(points):
    """从三个蓝色点中自动判断原点、X轴点、Y轴点
    输入:
    points: 三个蓝色点的像素坐标，每个点为(x, y)元组
    输出:
    origin, 原点像素坐标，(x, y)元组
    x_candidate, X轴点像素坐标，(x, y)元组
    y_candidate, Y轴点像素坐标，(x, y)元组
    """
    p1, p2, p3 = points # 三个蓝色点的像素坐标

    def vec(a, b):
        """计算向量ab"""
        return (b[0] - a[0], b[1] - a[1])

    def dot(v1, v2):
        """计算向量点积"""
        return v1[0] * v2[0] + v1[1] * v2[1]

    dot1 = abs(dot(vec(p1, p2), vec(p1, p3))) # 计算向量p1p2和p1p3的点积
    dot2 = abs(dot(vec(p2, p1), vec(p2, p3))) # 计算向量p2p1和p2p3的点积
    dot3 = abs(dot(vec(p3, p1), vec(p3, p2))) # 计算向量p3p1和p3p2的点积

    min_dot = min(dot1, dot2, dot3) # 找到点积最小的向量对
    origin, x_candidate, y_candidate = None, None, None # 初始化原点、X轴点、Y轴点候选

    if min_dot == dot1:
        origin, x_candidate, y_candidate = p1, p2, p3 # 原点为p1，X轴点为p2，Y轴点为p3
    elif min_dot == dot2:
        origin, x_candidate, y_candidate = p2, p1, p3 # 原点为p2，X轴点为p1，Y轴点为p3
    else:
        origin, x_candidate, y_candidate = p3, p1, p2 # 原点为p3，X轴点为p1，Y轴点为p2

    dx_x, dy_x = abs(x_candidate[0] - origin[0]), abs(x_candidate[1] - origin[1]) # 计算X轴点到原点的距离
    dx_y, dy_y = abs(y_candidate[0] - origin[0]), abs(y_candidate[1] - origin[1]) # 计算Y轴点到原点的距离

    if (dy_x / (dx_x + 1e-5)) > (dy_y / (dx_y + 1e-5)): # 如果Y轴点到原点的距离大于X轴点到原点的距离
        x_candidate, y_candidate = y_candidate, x_candidate # 交换X轴点和Y轴点候选

    return origin, x_candidate, y_candidate # 返回原点、X轴点、Y轴点候选


# ------------------ 相机标定部分 ------------------
def calibrate_camera():
    """相机标定模式
    参数:
    None
    返回:
    True: 标定成功
    或
    False: 标定失败
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) # 定义终止条件

    objp = np.zeros((CHESSBOARD_CORNER_SIZE[0] * CHESSBOARD_CORNER_SIZE[1], 3), np.float32) # 初始化棋盘格角点坐标
    objp[:, :2] = np.mgrid[0:CHESSBOARD_CORNER_SIZE[0], 0:CHESSBOARD_CORNER_SIZE[1]].T.reshape(-1, 2) # 生成棋盘格角点坐标
    objp *= SQUARE_SIZE_MM # 转换为毫米单位
    obj_points, img_points = [], [] # 初始化棋盘格角点坐标和棋盘格角点像素坐标

    cap = cv2.VideoCapture(CAMERA_INDEX) # 打开相机
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH) # 设置视频帧宽度
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT) # 设置视频帧高度
    if not cap.isOpened(): # 如果相机打开失败
        print("相机打开失败！")
        return False

    cv2.namedWindow("Camera_Calibration", cv2.WINDOW_NORMAL) # 创建相机标定窗口
    print("=" * 60)
    print("相机标定模式启动！请展示棋盘格，按空格保存图像")
    print("=" * 60)

    while True:
        ret, frame = cap.read() # 读取相机帧
        if not ret: # 如果读取失败
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # 转换为灰度图
        ret_corner, corners = cv2.findChessboardCorners(gray, CHESSBOARD_CORNER_SIZE, None) # 检测棋盘格角点

        if ret_corner: # 如果检测到棋盘格角点
            corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria) # 计算棋盘格角点像素坐标
            cv2.drawChessboardCorners(frame, CHESSBOARD_CORNER_SIZE, corners_sub, ret_corner) # 绘制棋盘格角点
            cv2.putText(frame, "Corner Detected! Press SPACE to save", (20, 30), # 显示检测到角点信息
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2) # 显示检测到角点信息
        else: # 如果未检测到棋盘格角点
            cv2.putText(frame, "No Chessboard Detected", (20, 30), # 显示未检测到棋盘格角点信息
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2) # 显示未检测到棋盘格角点信息

        cv2.putText(frame, f"Saved Images: {len(obj_points)}/{MIN_CALIB_IMAGES}", # 显示已保存图像数量
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2) # 显示已保存图像数量
        cv2.imshow("Camera_Calibration", frame) # 显示相机帧

        key = cv2.waitKey(1) & 0xFF # 等待用户按键
        if key == 27: # 如果用户按键为ESC
            break
        if key == ord(' '): # 如果用户按键为空格
            # 检查是否检测到棋盘格角点
            if ret_corner:
                obj_points.append(objp) # 添加棋盘格角点坐标
                img_points.append(corners_sub) # 添加棋盘格角点像素坐标
                print(f"已保存第{len(obj_points)}张图像") # 打印已保存图像数量
            else:
                print("未检测到角点") # 打印未检测到角点信息

    cap.release() # 释放相机
    cv2.destroyWindow("Camera_Calibration") # 销毁相机标定窗口

    if len(obj_points) < MIN_CALIB_IMAGES: # 如果已保存图像数量不足最小标定图像数量
        print(f"标定失败！图片不足 {MIN_CALIB_IMAGES} 张") # 打印标定失败信息
        return False

    print("正在计算标定参数...") # 打印正在计算标定参数信息
    h, w = FRAME_HEIGHT, FRAME_WIDTH
    ret_calib, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, (w, h), None, None)
    if not ret_calib:
        print("标定计算失败！") # 打印标定计算失败信息
        return False

    total_error = 0 # 初始化总误差为0
    for i in range(len(obj_points)): # 遍历每个棋盘格角点
        img_points2, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], mtx, dist) # 计算投影点
        error = cv2.norm(img_points[i], img_points2, cv2.NORM_L2) / len(img_points2) # 计算误差
        total_error += error # 累加误差
    mean_error = total_error / len(obj_points) # 计算平均误差

    newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h)) # 计算最优相机矩阵和ROI
    np.savez(CALIB_SAVE_PATH, mtx=mtx, dist=dist, newcameramtx=newcameramtx, roi=roi) # 保存标定参数

    print("=" * 60)
    print(f"相机标定完成！平均误差：{mean_error:.3f} 像素") # 打印平均误差
    print("=" * 60)
    return True


def load_camera_calib_params():
    """加载相机标定参数
    参数:
    None
    返回:
    True: 加载成功
    或
    False: 加载失败
    """
    global camera_mtx, camera_dist, mapx, mapy
    if not os.path.exists(CALIB_SAVE_PATH):
        print(f"未找到标定参数文件 {CALIB_SAVE_PATH}，请先运行相机标定模式")
        return False
    calib_data = np.load(CALIB_SAVE_PATH) # 加载标定参数文件
    camera_mtx = calib_data['mtx'] # 获取相机矩阵
    camera_dist = calib_data['dist'] # 获取畸变系数
    newcameramtx = calib_data['newcameramtx'] # 获取最优相机矩阵
    h, w = FRAME_HEIGHT, FRAME_WIDTH # 获取相机帧高度和宽度
    mapx, mapy = cv2.initUndistortRectifyMap(camera_mtx, camera_dist, None, newcameramtx, (w, h), 5) # 初始化去畸变映射
    print("相机标定参数加载成功")
    return True


def undistort_frame(frame):
    """去畸变相机帧
    参数:
    frame (numpy.ndarray): 输入的相机帧
    返回:
    numpy.ndarray: 去畸变后的相机帧
    """
    if mapx is None or mapy is None:
        return frame # 如果映射矩阵为空，直接返回原始帧
    return cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR) # 去畸变相机帧


def detect_circle_centroid(frame, hsv_lower, hsv_upper, is_red=False):
    """检测圆心坐标
    参数:
    frame (numpy.ndarray): 输入的相机帧
    hsv_lower (tuple): HSV颜色空间的下限值
    hsv_upper (tuple): HSV颜色空间的上限值
    is_red (bool, optional): 是否检测红色圆心。默认值为False。
    返回:
    list: 检测到的圆心坐标列表，每个元素为(x, y)格式
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) # 转换为HSV颜色空间
    if is_red:
        mask1 = cv2.inRange(hsv, hsv_lower[0], hsv_upper[0])
        mask2 = cv2.inRange(hsv, hsv_lower[1], hsv_upper[1])
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) # 开运算，去除小对象
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # 关闭运算，填充孔洞

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contours:
        area = cv2.contourArea(cnt) # 计算轮廓面积
        if area < MIN_AREA or area > MAX_AREA:
            continue
        perimeter = cv2.arcLength(cnt, True) # 计算轮廓周长
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2) # 计算轮廓圆形度
        if circularity < MIN_CIRCULARITY:
            continue
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"]) # 计算轮廓中心x坐标
            cy = int(M["m01"] / M["m00"]) # 计算轮廓中心y坐标
            centroids.append((cx, cy)) # 添加轮廓中心坐标
    return centroids, mask


def pixel_to_world(pixel_points, affine_mat):
    """将像素坐标转换为世界坐标
    参数:
    pixel_points (numpy.ndarray): 输入的像素坐标数组，每个元素为(x, y)格式
    affine_mat (numpy.ndarray): 输入的仿射变换矩阵
    返回:
    numpy.ndarray: 转换后的世界坐标数组，每个元素为(x, y)格式
    """
    if affine_mat is None:
        return None
    pts = np.float32(pixel_points).reshape(-1, 1, 2)
    world = cv2.transform(pts, affine_mat)
    return world.reshape(-1, 2)


def get_grid_index(world_x, world_y):
    """根据世界坐标获取棋盘格索引
    参数:
    world_x (float): 输入的世界坐标x值
    world_y (float): 输入的世界坐标y值
    返回:
    tuple: (row, col) 格子索引，(row, col) 表示棋盘的第 row行第 col列
    """
    if grid_cells is None: # 如果棋盘格边界为空，直接返回-1, -1
        return -1, -1
    for row in range(3):
        for col in range(3): # 遍历每个格子
            x_min, x_max, y_min, y_max = grid_cells[row][col] # 获取当前格子的边界
            # 使用min/max比较，兼容Y轴正向或反向的情况
            if (min(x_min, x_max) <= world_x <= max(x_min, x_max) and
                min(y_min, y_max) <= world_y <= max(y_min, y_max)):  # 如果世界坐标在当前格子范围内
                return row, col # 返回当前格子的索引
    return -1, -1 # 如果世界坐标不在任何棋盘格范围内，返回-1, -1


def draw_grid_on_frame(frame, affine_mat):
    """在棋盘上绘制棋盘格
    参数:
    frame (numpy.ndarray): 输入的棋盘帧
    affine_mat (numpy.ndarray): 像素->世界的仿射变换矩阵
    返回:
    None
    """
    if affine_mat is None or grid_cells is None: # 如果仿射变换矩阵或棋盘格边界为空，直接返回
        return
    # 计算逆仿射变换矩阵（世界坐标 -> 像素坐标），用于将世界坐标系中的格子边界转换回像素坐标进行绘制
    inv_affine = cv2.invertAffineTransform(affine_mat)
    for row in range(3):
        for col in range(3): # 遍历每个格子
            x_min, x_max, y_min, y_max = grid_cells[row][col] # 获取当前格子的边界（世界坐标）
            corners_world = np.float32([
                [x_min, y_min],
                [x_max, y_min],
                [x_max, y_max],
                [x_min, y_max]
            ])
            # 使用逆变换将世界坐标转换为像素坐标
            corners_pixel = cv2.transform(corners_world.reshape(-1, 1, 2), inv_affine).reshape(-1, 2).astype(np.int32) # 转换为像素坐标
            cv2.polylines(frame, [corners_pixel], isClosed=True, color=(0, 255, 255), thickness=2) # 绘制棋盘格边框
            center_world = np.float32([[(x_min + x_max) / 2, (y_min + y_max) / 2]]) # 计算当前格子的中心点世界坐标
            center_pixel = cv2.transform(center_world.reshape(-1, 1, 2), inv_affine).reshape(-1, 2).astype(np.int32) # 转换为像素坐标
            cv2.putText(frame, f"{row},{col}", tuple(center_pixel[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1) # 绘制当前格子的索引

# ------------------ 棋盘中心点计算与保存 ------------------
def compute_grid_centers(grid_cells):
    """
    根据每个格子的边界计算中心点世界坐标
    参数:
    grid_cells (list): 输入的棋盘格子边界列表，每个元素为(x_min, y_min, x_max, y_max)格式
    返回:
    3x3 列表，每个元素为 (center_x, center_y)格式
    """
    centers = [[None for _ in range(3)] for _ in range(3)]
    for row in range(3):
        for col in range(3):
            x_min, x_max, y_min, y_max = grid_cells[row][col]
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            centers[row][col] = (cx, cy)
    return centers


def save_grid_centers(grid_cells, output_path=GRID_CENTERS_SAVE_PATH):
    """保存棋盘格子中心点坐标到文本文件
    参数:
    grid_cells (list): 输入的棋盘格子边界列表，每个元素为(x_min, y_min, x_max, y_max)格式
    output_path (str): 输出的文本文件路径，默认值为 GRID_CENTERS_SAVE_PATH
    """
    centers = compute_grid_centers(grid_cells)
    with open(output_path, "w") as f:
        for row in range(3):
            for col in range(3):
                x, y = centers[row][col]
                f.write(f"{row} {col} {x:.2f} {y:.2f}\n") # 写入当前格子的索引和中心点坐标
    print(f"棋盘格子中心点坐标已保存到 {output_path}")

# ------------------ 棋盘标定模式 ------------------
def calibrate_board_mode():
    """棋盘标定模式
    参数:
    None
    返回:
    None
    """
    global affine_matrix, grid_cells # 全局变量，用于存储相机内参和棋盘格子边界

    if not load_camera_calib_params(): # 加载相机标定参数
        print("无法加载相机参数，请先运行相机标定")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX) # 打开相机
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH) # 设置相机帧宽度
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT) # 设置相机帧高度
    if not cap.isOpened():
        print("相机打开失败！")
        return

    cv2.namedWindow("Board Calibration", cv2.WINDOW_NORMAL) # 创建棋盘标定窗口
    cv2.namedWindow("HSV_Blue_Adjust", cv2.WINDOW_NORMAL) # 创建HSV调整窗口

    cv2.createTrackbar("Blue_H_Low", "HSV_Blue_Adjust", 29, 179, nothing) # 创建蓝色Hue低阈值滑块条
    cv2.createTrackbar("Blue_H_High", "HSV_Blue_Adjust", 155, 179, nothing) # 创建蓝色Hue高阈值滑块条
    cv2.createTrackbar("Blue_S_Low", "HSV_Blue_Adjust", 64, 255, nothing) # 创建蓝色Saturation低阈值滑块条
    cv2.createTrackbar("Blue_S_High", "HSV_Blue_Adjust", 226, 255, nothing) # 创建蓝色Saturation高阈值滑块条
    cv2.createTrackbar("Blue_V_Low", "HSV_Blue_Adjust", 50, 255, nothing) # 创建蓝色Value低阈值滑块条
    cv2.createTrackbar("Blue_V_High", "HSV_Blue_Adjust", 255, 255, nothing) # 创建蓝色Value高阈值滑块条

    print("=" * 60)
    print("棋盘标定模式启动")
    print("请确保画面中有三个蓝色圆片，用于建立世界坐标系")
    print("当坐标系建立成功后，请用鼠标依次点击中间格子的四个角点：")
    print("  顺序：左上 -> 右上 -> 右下 -> 左下")
    print("按 'c' 键清除已点击的点，按 'q' 退出标定")
    print("=" * 60)

    clicked_points = [] # 记录点击的点

    def mouse_callback(event, x, y, flags, param):
        """鼠标回调函数，记录点击的点"""
        nonlocal clicked_points
        if event == cv2.EVENT_LBUTTONDOWN: # 左键点击
            if len(clicked_points) < 4: # 只记录4个角点
                clicked_points.append((x, y)) # 记录点击的点
                print(f"已记录角点 {len(clicked_points)}: ({x}, {y})") # 打印点击的点坐标
            else:
                print("已经记录了4个角点，按 'c' 清除后重新点击") # 打印提示信息

    cv2.setMouseCallback("Board Calibration", mouse_callback) # 设置棋盘标定窗口点击的回调函数

    last_status = "" # 记录上一次操作状态
    while True: # 主循环
        ret, frame = cap.read() # 读取相机帧
        if not ret: # 如果读取失败
            break
        frame = undistort_frame(frame) # 畸变校正

        b_hl = cv2.getTrackbarPos("Blue_H_Low", "HSV_Blue_Adjust") # 获取蓝色Hue低阈值
        b_hh = cv2.getTrackbarPos("Blue_H_High", "HSV_Blue_Adjust") # 获取蓝色Hue高阈值
        b_sl = cv2.getTrackbarPos("Blue_S_Low", "HSV_Blue_Adjust") # 获取蓝色Saturation低阈值
        b_sh = cv2.getTrackbarPos("Blue_S_High", "HSV_Blue_Adjust") # 获取蓝色Saturation高阈值
        b_vl = cv2.getTrackbarPos("Blue_V_Low", "HSV_Blue_Adjust") # 获取蓝色Value低阈值
        b_vh = cv2.getTrackbarPos("Blue_V_High", "HSV_Blue_Adjust") # 获取蓝色Value高阈值
        blue_lower = np.array([b_hl, b_sl, b_vl]) # 蓝色下限阈值
        blue_upper = np.array([b_hh, b_sh, b_vh]) # 蓝色上限阈值

        blue_centroids, blue_mask = detect_circle_centroid(frame, blue_lower, blue_upper, is_red=False) # 检测蓝色圆点
        cv2.imshow("Blue_Mask", blue_mask) # 显示蓝色圆码

        for i, (cx, cy) in enumerate(blue_centroids): # 绘制蓝色圆点
            cv2.circle(frame, (cx, cy), 10, (255, 0, 0), 2) # 绘制蓝色圆点
            cv2.putText(frame, f"B{i+1}", (cx+15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2) # 绘制蓝色圆点编号

        if len(blue_centroids) == 3: # 如果检测到3个蓝色圆点
            try:
                origin_pix, x_pix, y_pix = determine_axes(blue_centroids) # 确定世界坐标系
                src_pts = np.float32([origin_pix, x_pix, y_pix]) # 源点坐标
                affine_matrix = cv2.getAffineTransform(src_pts, WORLD_POINTS) # 计算仿射变换矩阵
                current_blue_points = [origin_pix, x_pix, y_pix] # 当前蓝色圆点坐标
                cv2.line(frame, origin_pix, x_pix, (255, 0, 0), 2) # 绘制X轴
                cv2.line(frame, origin_pix, y_pix, (255, 0, 0), 2) # 绘制Y轴
                cv2.putText(frame, "X", (x_pix[0]+20, x_pix[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2) # 绘制X轴标签
                cv2.putText(frame, "Y", (y_pix[0], y_pix[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2) # 绘制Y轴标签
                cv2.putText(frame, "O", (origin_pix[0]-20, origin_pix[1]+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2) # 绘制原点标签
                last_status = "Coordinate system OK" # 坐标系建立成功
            except Exception as e:
                last_status = "Axis determination error" # 坐标系建立失败
                affine_matrix = None
        else:
            affine_matrix = None # 未检测到3个蓝色圆点
            last_status = f"Need 3 blue points, found {len(blue_centroids)}" # 提示需要3个蓝色圆点

        cv2.putText(frame, f"Status: {last_status}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if affine_matrix is not None else (0, 0, 255), 2) # 显示状态信息
        cv2.putText(frame, f"Click points: {len(clicked_points)}/4", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2) # 显示已点击的点数量

        for i, pt in enumerate(clicked_points): # 绘制已点击的点
            cv2.circle(frame, pt, 8, (0, 255, 255), -1) # 绘制已点击的点
            cv2.putText(frame, str(i+1), (pt[0]+10, pt[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2) # 绘制已点击的点编号

        if len(clicked_points) == 4 and affine_matrix is not None: # 如果点击了4个点
            corners_world = pixel_to_world(clicked_points, affine_matrix) # 转换为世界坐标
            if corners_world is not None and len(corners_world) == 4: # 如果转换成功
                # 用户点击顺序: [0]=左上, [1]=右上, [2]=右下, [3]=左下
                # 直接使用点击顺序确定各角的世界坐标，避免min/max导致的Y轴方向错误
                tl_world = corners_world[0]  # 左上角世界坐标
                tr_world = corners_world[1]  # 右上角世界坐标
                br_world = corners_world[2]  # 右下角世界坐标
                bl_world = corners_world[3]  # 左下角世界坐标

                # 中心格子的四条边（世界坐标）
                x_left_center = (tl_world[0] + bl_world[0]) / 2.0   # 左边界x
                x_right_center = (tr_world[0] + br_world[0]) / 2.0  # 右边界x
                y_top_center = (tl_world[1] + tr_world[1]) / 2.0     # 上边界y
                y_bottom_center = (bl_world[1] + br_world[1]) / 2.0  # 下边界y

                grid_w = x_right_center - x_left_center  # 格子宽度（应为正值）
                grid_h = y_bottom_center - y_top_center  # 格子高度（可能为负，取决于Y轴方向）

                print(f"\n点击点世界坐标: TL={tl_world}, TR={tr_world}, BR={br_world}, BL={bl_world}")
                print(f"中心格子边界: x=[{x_left_center:.1f}, {x_right_center:.1f}], y=[{y_top_center:.1f}, {y_bottom_center:.1f}]")
                print(f"格子尺寸: w={grid_w:.2f}, h={grid_h:.2f} (h<0表示Y轴向上)")

                # 根据中间格子大小，向外扩展生成完整的3x3棋盘网格
                # 中间格子为用户点击的区域(grid_cells[1][1])，其余8个格子根据相同尺寸外扩
                grid_cells = [[None]*3 for _ in range(3)]
                for row in range(3):
                    for col in range(3):  # 遍历棋盘格子
                        # 以中心格子(grid_cells[1][1])为基准，向四周扩展
                        # row=1,col=1 时为中心格子，范围为 [x_left, x_right] × [y_top, y_bottom]
                        # row<1 或 col<1 时向负方向扩展，row>1 或 col>1 时向正方向扩展
                        x_min = x_left_center + (col - 1) * grid_w  # 计算棋盘格子的左边界
                        x_max = x_left_center + col * grid_w         # 计算棋盘格子的右边界
                        y_min = y_top_center + (row - 1) * grid_h   # 计算棋盘格子的上边界
                        y_max = y_top_center + row * grid_h          # 计算棋盘格子的下边界
                        grid_cells[row][col] = (x_min, x_max, y_min, y_max)  # 记录棋盘格子的世界坐标范围

                # 打印调试信息：显示生成的9个格子坐标范围
                print("\n=== 棋盘网格生成结果 ===")
                print(f"中心格子(点击区域)大小: 宽={grid_w:.2f}mm, 高={grid_h:.2f}mm")
                print("各格子世界坐标范围(x_min, x_max, y_min, y_max)：")
                for row in range(3):
                    for col in range(3):
                        x_min, x_max, y_min, y_max = grid_cells[row][col]
                        center_x = (x_min + x_max) / 2
                        center_y = (y_min + y_max) / 2
                        is_center = "(中心)" if (row == 1 and col == 1) else ""
                        print(f"  [{row}][{col}]{is_center}: [{x_min:.1f}, {x_max:.1f}] × [{y_min:.1f}, {y_max:.1f}]  中心:({center_x:.1f}, {center_y:.1f})")

                with open(BOARD_CALIB_SAVE_PATH, 'wb') as f: # 保存棋盘标定数据
                    pickle.dump(grid_cells, f) # 保存棋盘格子的世界坐标范围
                print("棋盘标定成功！网格世界坐标范围已保存到", BOARD_CALIB_SAVE_PATH) # 打印棋盘标定成功信息

                # 保存棋盘格子中心点
                save_grid_centers(grid_cells, GRID_CENTERS_SAVE_PATH) # 保存棋盘格子中心点
                break
            else:
                print("角点世界坐标转换失败，请重新点击")

        cv2.imshow("Board Calibration", frame) # 显示棋盘标定画面
        key = cv2.waitKey(1) & 0xFF # 等待用户按键
        if key == ord('q'): # 如果用户按下了q键
            print("用户退出标定")
            break
        elif key == ord('c'): # 如果用户按下了c键
            clicked_points.clear()
            print("已清除所有点击点")

    cap.release() # 释放相机
    cv2.destroyAllWindows() # 关闭所有窗口


# ------------------ 实时识别主函数（支持末端/棋盘切换） ------------------
def realtime_main():
    """实时识别主函数（支持末端/棋盘切换 + 棋盘外棋子识别）
    参数:
    None
    返回:
    None
    """
    global affine_matrix, grid_cells, current_mode # 仿射变换矩阵、棋盘格子边界、当前运行模式
    global last_detected_board, stable_counter, last_output_board, last_print_time # 上一次检测到棋盘的状态、计数器、输出棋盘状态、打印时间

    # 加载棋盘标定数据（如果存在）
    if os.path.exists(BOARD_CALIB_SAVE_PATH):
        with open(BOARD_CALIB_SAVE_PATH, 'rb') as f:
            grid_cells = pickle.load(f)
        print("棋盘标定数据加载成功")
    else:
        print("未找到棋盘标定文件，棋盘识别模式将不可用，但仍可进行末端识别")
        grid_cells = None

    if not load_camera_calib_params():
        print("无法加载相机参数，请先运行相机标定")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX) # 打开相机
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH) # 设置视频帧宽度
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT) # 设置视频帧高度
    if not cap.isOpened():
        print("相机打开失败！")
        return

    cv2.namedWindow("RealTime Recognition", cv2.WINDOW_NORMAL) # 创建实时识别窗口
    cv2.namedWindow("HSV_Adjust", cv2.WINDOW_NORMAL) # 创建HSV调整窗口

    # 蓝色滑条
    cv2.createTrackbar("Blue_H_Low", "HSV_Adjust", 29, 179, nothing) # 创建蓝色色度下限滑条
    cv2.createTrackbar("Blue_H_High", "HSV_Adjust", 155, 179, nothing) # 创建蓝色色度上限滑条
    cv2.createTrackbar("Blue_S_Low", "HSV_Adjust", 64, 255, nothing) # 创建蓝色饱和度下限滑条
    cv2.createTrackbar("Blue_S_High", "HSV_Adjust", 226, 255, nothing) # 创建蓝色饱和度上限滑条
    cv2.createTrackbar("Blue_V_Low", "HSV_Adjust", 50, 255, nothing) # 创建蓝色值下限滑条
    cv2.createTrackbar("Blue_V_High", "HSV_Adjust", 255, 255, nothing) # 创建蓝色值上限滑条

    # 红色滑条（末端识别用）
    cv2.createTrackbar("Red_H_Low1", "HSV_Adjust", 0, 179, nothing) # 创建红色色度下限滑条
    cv2.createTrackbar("Red_H_High1", "HSV_Adjust", 10, 179, nothing) # 创建红色色度上限滑条
    cv2.createTrackbar("Red_H_Low2", "HSV_Adjust", 160, 179, nothing) # 创建红色色度下限滑条
    cv2.createTrackbar("Red_H_High2", "HSV_Adjust", 179, 179, nothing) # 创建红色色度上限滑条
    cv2.createTrackbar("Red_S_Low", "HSV_Adjust", 100, 255, nothing) # 创建红色饱和度下限滑条
    cv2.createTrackbar("Red_S_High", "HSV_Adjust", 255, 255, nothing) # 创建红色饱和度上限滑条
    cv2.createTrackbar("Red_V_Low", "HSV_Adjust", 50, 255, nothing) # 创建红色值下限滑条
    cv2.createTrackbar("Red_V_High", "HSV_Adjust", 255, 255, nothing) # 创建红色值上限滑条

    # 绿色滑条（棋盘识别用）
    cv2.createTrackbar("Green_H_Low", "HSV_Adjust", 40, 179, nothing) # 创建绿色色度下限滑条
    cv2.createTrackbar("Green_H_High", "HSV_Adjust", 80, 179, nothing) # 创建绿色色度上限滑条
    cv2.createTrackbar("Green_S_Low", "HSV_Adjust", 50, 255, nothing) # 创建绿色饱和度下限滑条
    cv2.createTrackbar("Green_S_High", "HSV_Adjust", 255, 255, nothing) # 创建绿色饱和度上限滑条
    cv2.createTrackbar("Green_V_Low", "HSV_Adjust", 50, 255, nothing) # 创建绿色值下限滑条
    cv2.createTrackbar("Green_V_High", "HSV_Adjust", 255, 255, nothing) # 创建绿色值上限滑条

    # 紫色滑条（棋盘识别用）
    cv2.createTrackbar("Purple_H_Low", "HSV_Adjust", 125, 179, nothing) # 创建紫色色度下限滑条
    cv2.createTrackbar("Purple_H_High", "HSV_Adjust", 165, 179, nothing) # 创建紫色色度上限滑条
    cv2.createTrackbar("Purple_S_Low", "HSV_Adjust", 50, 255, nothing) # 创建紫色饱和度下限滑条
    cv2.createTrackbar("Purple_S_High", "HSV_Adjust", 255, 255, nothing) # 创建紫色饱和度上限滑条
    cv2.createTrackbar("Purple_V_Low", "HSV_Adjust", 50, 255, nothing) # 创建紫色值下限滑条
    cv2.createTrackbar("Purple_V_High", "HSV_Adjust", 255, 255, nothing) # 创建紫色值上限滑条

    print("=" * 60)
    print("实时识别模式启动（默认末端识别）")
    print("按键说明：")
    print("  't' : 切换识别模式（末端识别 <-> 棋盘识别）")
    print("  'q' : 退出程序")
    print("=" * 60)

    # 初始化棋盘识别稳定性变量
    last_detected_board = None # 上一次检测到棋盘的状态
    stable_counter = 0 # 稳定性计数器
    last_output_board = None # 上一次输出的棋盘状态
    last_print_time = time.time() # 上一次打印时间

    while True:
        ret, frame = cap.read() # 读取视频帧
        if not ret:
            print("画面读取失败！")
            break
        frame = undistort_frame(frame) # 畸变校正

        # 获取蓝色阈值
        b_hl = cv2.getTrackbarPos("Blue_H_Low", "HSV_Adjust") # 蓝色色度下限
        b_hh = cv2.getTrackbarPos("Blue_H_High", "HSV_Adjust") # 蓝色色度上限
        b_sl = cv2.getTrackbarPos("Blue_S_Low", "HSV_Adjust") # 蓝色饱和度下限
        b_sh = cv2.getTrackbarPos("Blue_S_High", "HSV_Adjust") # 蓝色饱和度上限
        b_vl = cv2.getTrackbarPos("Blue_V_Low", "HSV_Adjust") # 蓝色值下限
        b_vh = cv2.getTrackbarPos("Blue_V_High", "HSV_Adjust") # 蓝色值上限
        blue_lower = np.array([b_hl, b_sl, b_vl]) # 蓝色下限
        blue_upper = np.array([b_hh, b_sh, b_vh]) # 蓝色上限

        blue_centroids, _ = detect_circle_centroid(frame, blue_lower, blue_upper, is_red=False) # 检测蓝色圆心

        # 更新仿射矩阵
        if len(blue_centroids) == 3: # 确保检测到3个蓝色圆心
            try:
                origin_pix, x_pix, y_pix = determine_axes(blue_centroids) # 确定棋盘坐标系
                src_pts = np.float32([origin_pix, x_pix, y_pix]) # 棋盘坐标系点
                affine_matrix = cv2.getAffineTransform(src_pts, WORLD_POINTS) # 计算仿射矩阵
                # 绘制坐标系
                cv2.line(frame, origin_pix, x_pix, (255, 0, 0), 2)
                cv2.line(frame, origin_pix, y_pix, (255, 0, 0), 2)
                cv2.putText(frame, "X", (x_pix[0]+20, x_pix[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2)
                cv2.putText(frame, "Y", (y_pix[0], y_pix[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2)
                cv2.putText(frame, "O", (origin_pix[0]-20, origin_pix[1]+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2)
            except Exception as e:
                affine_matrix = None
        else:
            affine_matrix = None

        # 获取其他颜色阈值
        # 红色
        r_hl1 = cv2.getTrackbarPos("Red_H_Low1", "HSV_Adjust")
        r_hh1 = cv2.getTrackbarPos("Red_H_High1", "HSV_Adjust")
        r_hl2 = cv2.getTrackbarPos("Red_H_Low2", "HSV_Adjust")
        r_hh2 = cv2.getTrackbarPos("Red_H_High2", "HSV_Adjust")
        r_sl = cv2.getTrackbarPos("Red_S_Low", "HSV_Adjust")
        r_sh = cv2.getTrackbarPos("Red_S_High", "HSV_Adjust")
        r_vl = cv2.getTrackbarPos("Red_V_Low", "HSV_Adjust")
        r_vh = cv2.getTrackbarPos("Red_V_High", "HSV_Adjust")
        red_lower = [np.array([r_hl1, r_sl, r_vl]), np.array([r_hl2, r_sl, r_vl])]
        red_upper = [np.array([r_hh1, r_sh, r_vh]), np.array([r_hh2, r_sh, r_vh])]

        # 绿色
        g_hl = cv2.getTrackbarPos("Green_H_Low", "HSV_Adjust")
        g_hh = cv2.getTrackbarPos("Green_H_High", "HSV_Adjust")
        g_sl = cv2.getTrackbarPos("Green_S_Low", "HSV_Adjust")
        g_sh = cv2.getTrackbarPos("Green_S_High", "HSV_Adjust")
        g_vl = cv2.getTrackbarPos("Green_V_Low", "HSV_Adjust")
        g_vh = cv2.getTrackbarPos("Green_V_High", "HSV_Adjust")
        green_lower = np.array([g_hl, g_sl, g_vl])
        green_upper = np.array([g_hh, g_sh, g_vh])

        # 紫色
        p_hl = cv2.getTrackbarPos("Purple_H_Low", "HSV_Adjust")
        p_hh = cv2.getTrackbarPos("Purple_H_High", "HSV_Adjust")
        p_sl = cv2.getTrackbarPos("Purple_S_Low", "HSV_Adjust")
        p_sh = cv2.getTrackbarPos("Purple_S_High", "HSV_Adjust")
        p_vl = cv2.getTrackbarPos("Purple_V_Low", "HSV_Adjust")
        p_vh = cv2.getTrackbarPos("Purple_V_High", "HSV_Adjust")
        purple_lower = np.array([p_hl, p_sl, p_vl])
        purple_upper = np.array([p_hh, p_sh, p_vh])

        # 检测所有颜色的圆片
        red_centroids, _ = detect_circle_centroid(frame, red_lower, red_upper, is_red=True) # 检测红色圆心
        green_centroids, _ = detect_circle_centroid(frame, green_lower, green_upper, is_red=False) # 检测绿色圆心
        purple_centroids, _ = detect_circle_centroid(frame, purple_lower, purple_upper, is_red=False) # 检测紫色圆心

        # 绘制蓝色圆点（始终绘制）
        for i, (cx, cy) in enumerate(blue_centroids):
            cv2.circle(frame, (cx, cy), 10, (255, 0, 0), 2)
            cv2.putText(frame, f"B{i+1}", (cx+15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # 根据当前模式处理
        mode_text = ""
        if current_mode == "end": # 末端识别模式
            mode_text = "Mode: End Effector Tracking (press 't' to switch to Board Recognition)"
            # 末端识别逻辑
            if affine_matrix is not None and len(red_centroids) > 0:
                red_cx, red_cy = red_centroids[0]
                cv2.circle(frame, (red_cx, red_cy), 12, (0, 0, 255), 3)
                cv2.putText(frame, "Actuator", (red_cx+15, red_cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)

                # 坐标转换
                pixel_point = np.float32([[[red_cx, red_cy]]])
                world_point = cv2.transform(pixel_point, affine_matrix)
                world_x = round(world_point[0][0][0], 2)
                world_y = round(world_point[0][0][1], 2)

                cv2.putText(frame, f"X: {world_x} mm", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)
                cv2.putText(frame, f"Y: {world_y} mm", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)

                # 终端输出（频率控制）
                current_time = time.time()
                if (current_time - last_print_time) >= (1.0 / COORD_PRINT_FPS):
                    print(f"执行器实时坐标：X={world_x} mm | Y={world_y} mm")
                    last_print_time = current_time
            else:
                cv2.putText(frame, "No Red Actuator Detected (or no blue reference)", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)
        else:  # 棋盘识别模式
            mode_text = "Mode: Board Recognition (press 't' to switch to End Effector Tracking)"
            # 棋盘识别逻辑
            if grid_cells is None:
                cv2.putText(frame, "Board not calibrated! Please run board calibration first.", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)
            else:
                # 绘制棋盘网格
                if affine_matrix is not None:
                    draw_grid_on_frame(frame, affine_matrix)

                # 构建棋盘状态
                new_board_state = [[0,0,0],[0,0,0],[0,0,0]]
                # 收集棋盘外棋子
                outside_green = []   # 存储 (cx, cy, wx, wy)
                outside_purple = []  # 存储 (cx, cy, wx, wy)

                # 绿色棋子
                for (cx, cy) in green_centroids:
                    world_pt = pixel_to_world([(cx, cy)], affine_matrix)
                    if world_pt is not None:
                        wx, wy = world_pt[0]  # 提取世界坐标
                        row, col = get_grid_index(wx, wy)  # 获取棋盘网格索引
                        if row != -1:
                            new_board_state[row][col] = 2  # 绿色棋子
                        else:
                            outside_green.append((cx, cy, wx, wy))  # 存储棋盘外绿色棋子信息
                        # 绘制棋子
                        cv2.circle(frame, (cx, cy), 12, (0, 255, 0), -1)  # 绿色棋子
                        cv2.putText(frame, "G", (cx-5, cy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0),2)  # 绿色棋子标签
                        # 显示世界坐标和匹配结果（调试用）
                        coord_text = f"({row},{col})" if row != -1 else f"OUT({wx:.0f},{wy:.0f})"
                        cv2.putText(frame, coord_text, (cx+15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),2)

                # 紫色棋子
                for (cx, cy) in purple_centroids:
                    world_pt = pixel_to_world([(cx, cy)], affine_matrix)  # 转换为世界坐标
                    if world_pt is not None:
                        wx, wy = world_pt[0]  # 提取世界坐标
                        row, col = get_grid_index(wx, wy)  # 获取棋盘网格索引
                        if row != -1:
                            new_board_state[row][col] = 1  # 紫色棋子
                        else:
                            outside_purple.append((cx, cy, wx, wy))  # 存储棋盘外紫色棋子信息
                        cv2.circle(frame, (cx, cy), 12, (128, 0, 128), -1)  # 紫色棋子
                        cv2.putText(frame, "P", (cx-5, cy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0),2)  # 紫色棋子标签
                        # 显示世界坐标和匹配结果（调试用）
                        coord_text = f"({row},{col})" if row != -1 else f"OUT({wx:.0f},{wy:.0f})"
                        cv2.putText(frame, coord_text, (cx+15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,0,128),2)

                # 棋盘稳定性输出（包含棋盘外棋子信息）
                current_board = np.array(new_board_state)
                if affine_matrix is not None:
                    if last_detected_board is None:  # 初始化棋盘状态
                        last_detected_board = current_board.copy()
                        stable_counter = 1
                    else:  # 检查棋盘状态是否稳定
                        if np.array_equal(current_board, last_detected_board):  # 棋盘状态未变化
                            stable_counter += 1
                        else:  # 棋盘状态变化
                            stable_counter = 0
                            last_detected_board = current_board.copy()

                    if stable_counter >= STABLE_FRAMES:  # 棋盘状态稳定
                        if last_output_board is None or not np.array_equal(current_board, last_output_board):  # 棋盘状态变化
                            last_output_board = current_board.copy()
                            print("\n当前棋盘状态（1=紫，2=绿，0=空）：")
                            for row in current_board:  # 输出当前棋盘状态
                                print(row.tolist())
                            # 输出棋盘外棋子信息
                            if outside_green or outside_purple:
                                print("棋盘外棋子：")
                                for _,_,wx,wy in outside_green:
                                    print(f"  绿色棋子 位置: ({wx:.2f}, {wy:.2f}) mm")
                                for _,_,wx,wy in outside_purple:
                                    print(f"  紫色棋子 位置: ({wx:.2f}, {wy:.2f}) mm")
                            print("-" * 30)

        # 显示模式提示
        cv2.putText(frame, mode_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)  # 显示当前模式
        if affine_matrix is None:
            cv2.putText(frame, "Warning: Need exactly 3 blue points for coordinate system", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)  # 显示警告信息

        cv2.imshow("RealTime Recognition", frame)  # 显示实时画面

        key = cv2.waitKey(1) & 0xFF #等待用户点击
        if key == ord('q'):  # 退出程序
            print("程序退出")
            break
        elif key == ord('t'):  # 切换模式
            # 切换模式
            current_mode = "board" if current_mode == "end" else "end"  # 切换模式
            # 切换时重置棋盘稳定性状态
            last_detected_board = None
            stable_counter = 0
            last_output_board = None
            print(f"已切换至 {'棋盘识别' if current_mode == 'board' else '末端识别'} 模式")

    cap.release()  # 释放相机资源
    cv2.destroyAllWindows()  # 关闭所有窗口


# ------------------ 主程序入口 ------------------
if __name__ == "__main__":
    # 首先确保相机已标定
    if not os.path.exists(CALIB_SAVE_PATH):
        print("未检测到相机标定参数，请先运行相机标定模式")
        if calibrate_camera():
            print("相机标定完成")
        else:
            print("相机标定失败，程序退出")
            exit(1)

    # 模式选择菜单
    print("\n请选择运行模式：")
    print("1. 相机标定（重新标定）")
    print("2. 棋盘标定（生成3x3网格）")
    print("3. 实时识别（末端识别/棋盘识别可切换）")
    choice = input("请输入数字 (1/2/3): ").strip()

    if choice == '1':
        calibrate_camera()
    elif choice == '2':
        calibrate_board_mode()
    elif choice == '3':
        realtime_main()
    else:
        print("无效输入，退出")