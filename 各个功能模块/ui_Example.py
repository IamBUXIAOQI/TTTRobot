import tkinter as tk
from tkinter import ttk

def create_ui():
    root = tk.Tk()
    root.title("井字棋机器人上位机")
    root.geometry("1200x700")
    root.configure(bg="#f0f2f5")

    # 定义颜色方案
    colors = {
        "camera": "#e3f2fd",
        "board": "#fff3e0",
        "robot": "#e8f5e9",
        "serial": "#fce4ec",
        "log": "#f3e5f5"
    }

    # 主框架（分为左右两大部分）
    main_frame = tk.Frame(root, bg="#f0f2f5")
    main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

    # ---------------- 左侧区域 ----------------
    left_frame = tk.Frame(main_frame, bg="#f0f2f5")
    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

    # 1. 相机识别区
    camera_frame = tk.LabelFrame(
        left_frame, text="相机识别区", bg=colors["camera"], font=("微软雅黑", 12, "bold")
    )
    camera_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

    # 相机画面
    camera_view = tk.Label(
        camera_frame, text="相机画面", bg="#bbdefb", font=("微软雅黑", 16)
    )
    camera_view.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    # 相机控制按钮行 - 使用pack布局使其居中
    camera_controls = tk.Frame(camera_frame, bg=colors["camera"])
    camera_controls.pack(fill=tk.X, padx=10, pady=10)

    # 内部容器来实现居中效果
    button_container = tk.Frame(camera_controls, bg=colors["camera"])
    button_container.pack(anchor=tk.CENTER)

    # 相机编号输入框
    tk.Label(button_container, text="相机编号", bg=colors["camera"], font=("微软雅黑", 11)).grid(row=0, column=0, padx=5, pady=5)
    camera_entry = ttk.Entry(button_container, width=5)
    camera_entry.grid(row=0, column=1, padx=10, pady=5)

    # 棋盘标定按钮
    board_calib_btn = ttk.Button(button_container, text="棋盘标定")
    board_calib_btn.grid(row=0, column=2, padx=15, pady=5)

    # 相机标定按钮
    camera_calib_btn = ttk.Button(button_container, text="相机标定")
    camera_calib_btn.grid(row=0, column=3, padx=15, pady=5)

    # 调整参数按钮
    adjust_parameters_btn = ttk.Button(button_container, text="调整参数")
    adjust_parameters_btn.grid(row=0, column=4, padx=15, pady=5)

    # 2. 串口操作区
    serial_frame = tk.LabelFrame(
        left_frame, text="串口操作区", bg=colors["serial"], font=("微软雅黑", 12, "bold")
    )
    serial_frame.pack(fill=tk.X, pady=5, padx=5)

    serial_controls = tk.Frame(serial_frame, bg=colors["serial"])
    serial_controls.pack(fill=tk.X, padx=10, pady=10)

    # 串口下拉框
    tk.Label(serial_controls, text="串口", bg=colors["serial"], font=("微软雅黑", 11)).grid(row=0, column=0, padx=5)
    serial_combo = ttk.Combobox(serial_controls, width=10, state="readonly")
    serial_combo.grid(row=0, column=1, padx=5)

    # 波特率下拉框
    tk.Label(serial_controls, text="波特率", bg=colors["serial"], font=("微软雅黑", 11)).grid(row=0, column=2, padx=15)
    baud_combo = ttk.Combobox(serial_controls, width=10, state="readonly")
    baud_combo.grid(row=0, column=3, padx=5)

    # 刷新串口按钮
    refresh_btn = ttk.Button(serial_controls, text="刷新串口")
    refresh_btn.grid(row=0, column=4, padx=15)

    # 打开串口按钮
    connect_btn = ttk.Button(serial_controls, text="打开串口")
    connect_btn.grid(row=0, column=5, padx=5)

    # ---------------- 右上区域 ----------------
    right_top_frame = tk.Frame(main_frame, bg="#f0f2f5")
    right_top_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=5)

    # 1. 棋盘识别区
    board_frame = tk.LabelFrame(
        right_top_frame, text="棋盘识别", bg=colors["board"], font=("微软雅黑", 12, "bold")
    )
    board_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=5, padx=5)

    # 棋盘格子（用9个Label模拟）
    board_grid = tk.Frame(board_frame, bg=colors["board"])
    board_grid.pack(padx=10, pady=10)

    for i in range(3):
        for j in range(3):
            cell = tk.Label(
                board_grid, bg="#ffe0b2", width=6, height=3, relief=tk.SUNKEN, bd=1
            )
            cell.grid(row=i, column=j, padx=3, pady=3)

    # 状态文本
    status_label = tk.Label(
        board_frame,
        text="棋盘状态\n机器人下一步操作",
        bg=colors["board"],
        font=("微软雅黑", 11),
        justify=tk.CENTER
    )
    status_label.pack(pady=5)

    # 当前操作状态
    current_status = tk.Label(
        board_frame, text="当前操作状态", bg="#ffcc80", font=("微软雅黑", 11), width=20
    )
    current_status.pack(pady=10, padx=10, fill=tk.X)

    # 2. 机器人操作区
    robot_frame = tk.LabelFrame(
        right_top_frame, text="机器人操作", bg=colors["robot"], font=("微软雅黑", 12, "bold")
    )
    robot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=5, padx=5)

    robot_controls = tk.Frame(robot_frame, bg=colors["robot"])
    robot_controls.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    # 运行模式下拉框
    mode_label = tk.Label(
        robot_controls,
        text="机器人运行模式选择\n(示教器/上位机)",
        bg=colors["robot"],
        font=("微软雅黑", 11),
        justify=tk.CENTER
    )
    mode_label.pack(pady=5, fill=tk.X)
    mode_combo = ttk.Combobox(robot_controls, state="readonly")
    mode_combo.pack(pady=5, fill=tk.X)

    # 上位机控制按钮
    control_btn = ttk.Button(robot_controls, text="上位机手动控制机器人\n")
    control_btn.pack(pady=5, fill=tk.X)

    # 棋子与先后手选择
    piece_label = tk.Label(
        robot_controls, text="机器人棋子与先后手选择", bg=colors["robot"], font=("微软雅黑", 11)
    )
    piece_label.pack(pady=5, fill=tk.X)
    piece_combo = ttk.Combobox(robot_controls, state="readonly")
    piece_combo.pack(pady=5, fill=tk.X)

    # 启动机器人按钮
    start_robot_btn = ttk.Button(robot_controls, text="启动机器人")
    start_robot_btn.pack(pady=10, fill=tk.X)

    # ---------------- 右下日志输出区 ----------------
    log_frame = tk.LabelFrame(
        main_frame, text="日志输出", bg=colors["log"], font=("微软雅黑", 12, "bold")
    )
    log_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=5, padx=5)

    # 日志框（带滚动条）
    log_text_frame = tk.Frame(log_frame, bg=colors["log"])
    log_text_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    log_scroll = tk.Scrollbar(log_text_frame)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    log_text = tk.Text(
        log_text_frame,
        bg="#e1bee7",
        font=("Consolas", 10),
        yscrollcommand=log_scroll.set
    )
    log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    log_scroll.config(command=log_text.yview)

    root.mainloop()

if __name__ == "__main__":
    create_ui()