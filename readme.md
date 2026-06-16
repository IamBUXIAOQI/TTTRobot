# TTTrobot — 井字棋机器人上位机 详细设计文档

## 目录

1. [系统概述](#1-系统概述)
2. [系统架构](#2-系统架构)
3. [模块详解](#3-模块详解)
   - [Config — 统一配置](#31-config--统一配置)
   - [FSM — 有限状态机](#32-fsm--有限状态机)
   - [TicTacToeAI — AI决策引擎](#33-tictactoeai--ai决策引擎)
   - [VisionSystem — 视觉子系统](#34-visionsystem--视觉子系统)
   - [SerialManager — 串口通信](#35-serialmanager--串口通信)
   - [VisualServoController — 视觉伺服](#36-visualservocontroller--视觉伺服)
   - [CalibrationDialogs — 标定过程](#37-calibrationdialogs--标定过程)
   - [GamepadManager — 手柄管理](#38-gamepadmanager--手柄管理)
   - [TTTrobotApp — 主应用](#39-tttrobotapp--主应用)
   - [DebugWindow — 调试窗口](#310-debugwindow--调试窗口)
   - [HSVAdjustWindow — HSV调参](#311-hsvadjustwindow--hsv调参)
4. [核心算法](#4-核心算法)
5. [坐标系统](#5-坐标系统)
6. [串口指令协议](#6-串口指令协议)

---

## 1. 系统概述

TTTrobot 是一个基于视觉伺服的井字棋机器人上位机系统。系统通过 USB 摄像头实时识别棋盘和棋子状态，利用 AI 算法决策落子位置，通过串口控制三轴机器人完成取子、落子动作，实现完整的人机对弈。

### 硬件组成

| 组件 | 说明 |
|------|------|
| USB摄像头 | 垂直安装于棋盘上方，实时采集图像 |
| 三轴运动平台 | X/Y 轴步进电机 + Z 轴吸盘升降 |
| 下位机控制器 | 通过串口接收指令，驱动步进电机和吸盘 |
| 标定辅助物 | 三个蓝色圆片（建立坐标系）、标准棋盘格（相机内参标定） |
| 棋子 | 绿色/紫色圆片两种颜色，有末端红色标记圆片 |
| PS手柄（可选） | 用于手动遥控机器人末端 |

### 软件技术栈

- **GUI**: Tkinter
- **视觉**: OpenCV (cv2)
- **计算**: NumPy
- **串口**: pyserial
- **手柄**: pygame
- **图像**: PIL/Pillow

---

## 2. 系统架构

### 2.1 类关系图

```mermaid
classDiagram
    class Config {
        +相机参数
        +标定参数
        +HSV阈值
        +速度控制参数
        +视差校正参数
        +UI配色
        +save_hsv()
        +load_hsv()
    }

    class FSMState {
        <<enumeration>>
        IDLE
        CONFIGURED
        HOME
        BOARD_SCAN
        AI_CALCULATE
        PICK_PIECE
        PLACE_PIECE
        WAIT_USER
        GAME_OVER
        PAUSED
        ERROR
    }

    class TicTacToeAI {
        -difficulty: str
        +get_best_move(board, player)
        -_score_move(board, player, r, c)
        -_move_hard()
        -_move_easy()
        -_move_beginner()
        +check_winner(board, player)*
        +is_board_full(board)*
    }

    class VisionSystem {
        -camera_mtx
        -camera_dist
        -affine_matrix
        -grid_cells
        -zero_position
        -frame
        +start_camera()
        +stop_camera()
        +get_frame()
        +pixel_to_world()
        +world_to_pixel()
        +detect_circle_centroid()
        +annotate_frame()
        +correct_parallax()
        +get_end_effector_world()
        +get_stable_board()
    }

    class SerialManager {
        -ser: Serial
        +open(port, baud)
        +close()
        +send(cmd)
        +enable_all()
        +disable_all()
        +set_speed_x/y()
        +set_direction_x/y()
        +start_x/y()
        +stop_x/y()
        +suction_on/off()
    }

    class VisualServoController {
        -vision: VisionSystem
        -serial: SerialManager
        +go_home()
        +move_to_grid(row, col)
        +move_to_position(x, y)
        -_move_to_target(x, y)
        +stop()
    }

    class CalibrationDialogs {
        +calibrate_camera(vision, log)*
        +calibrate_board(vision, log)*
    }

    class GamepadManager {
        -controller: Joystick
        +init()
        +poll()
        +get_joystick()
        +is_pressed(btn)
        +just_pressed(btn)
    }

    class TTTrobotApp {
        -vision: VisionSystem
        -serial_mgr: SerialManager
        -servo: VisualServoController
        -ai: TicTacToeAI
        -gamepad: GamepadManager
        -fsm_state: FSMState
        +start_robot()
        +stop_robot()
        -_fsm_loop()
        -_wait_user_move()
        -_validate_user_move()
    }

    class DebugWindow {
        +轴线控制
        +吸盘控制
        +手柄调试
    }

    class HSVAdjustWindow {
        +实时HSV调节
        +蒙版预览
    }

    TTTrobotApp --> VisionSystem
    TTTrobotApp --> SerialManager
    TTTrobotApp --> VisualServoController
    TTTrobotApp --> TicTacToeAI
    TTTrobotApp --> GamepadManager
    TTTrobotApp --> FSMState
    TTTrobotApp --> Config
    VisualServoController --> VisionSystem
    VisualServoController --> SerialManager
    DebugWindow --> VisionSystem
    DebugWindow --> SerialManager
    DebugWindow --> VisualServoController
    DebugWindow --> GamepadManager
    HSVAdjustWindow --> VisionSystem
    HSVAdjustWindow --> Config
```

### 2.2 数据流架构

```mermaid
flowchart LR
    subgraph 输入层
        CAM[USB摄像头]
        GPD[PS手柄]
        UI[用户界面操作]
    end

    subgraph 视觉层
        VIS[VisionSystem]
        CAL[去畸变]
        HUE[HSV颜色分割]
        AFF[仿射变换]
        STA[稳定性滤波]
    end

    subgraph 决策层
        AI[TicTacToeAI]
        FSM[FSM状态机]
    end

    subgraph 执行层
        SRV[VisualServoController]
        SER[SerialManager]
    end

    subgraph 输出层
        ROBOT[机器人下位机]
        DISP[GUI显示]
    end

    CAM --> VIS --> CAL --> HUE --> AFF --> STA
    STA --> AI
    STA --> FSM
    AI --> FSM
    FSM --> SRV --> SER --> ROBOT
    GPD --> FSM
    UI --> FSM
    VIS --> DISP
```

---

## 3. 模块详解

### 3.1 Config — 统一配置

**位置**: 第 27 行  
**类型**: 纯静态类，所有属性通过类名直接访问

#### 参数分组

| 参数组 | 关键参数 | 说明 |
|--------|----------|------|
| 相机参数 | `CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT` | 1280×720@30fps |
| 标定文件 | `CAMERA_CALIB_PATH`, `BOARD_CALIB_PATH` | 持久化存储路径 |
| HSV阈值 | `HSV` 字典 | 蓝/红/绿/紫四色阈值 |
| 速度控制 | `MAX_SPEED=1000`, `LOW_SPEED=400`, `STOP_TOLERANCE=1.0mm` | 伺服控制参数 |
| 检测滤波 | `MIN_AREA`, `MIN_CIRCULARITY`, `STABLE_FRAMES=30` | 圆检测与稳定滤波 |
| 视差校正 | `CAMERA_HEIGHT_MM`, `END_EFFECTOR_HEIGHT_MM` | 小孔成像校正 |

---

### 3.2 FSM — 有限状态机

#### 状态定义

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> CONFIGURED : 标定完成
    CONFIGURED --> HOME : 启动机器人
    HOME --> BOARD_SCAN : 回零完成
    BOARD_SCAN --> WAIT_USER : 后手模式
    BOARD_SCAN --> AI_CALCULATE : 先手模式

    state 主循环 {
        AI_CALCULATE --> PICK_PIECE : AI决策完成
        PICK_PIECE --> PLACE_PIECE : 棋子已吸取
        PLACE_PIECE --> HOME : 棋子已放置
        HOME --> BOARD_SCAN : 扫描判断胜负
        BOARD_SCAN --> WAIT_USER : 等待用户
        WAIT_USER --> HOME : 用户已落子
    }

    主循环 --> GAME_OVER : 胜负已分/平局
    WAIT_USER --> PAUSED : 违规操作
    PAUSED --> WAIT_USER : 棋盘恢复

    GAME_OVER --> IDLE
    CONFIGURED --> IDLE : 停止
```

#### 状态说明

| 状态 | 相机模式 | 说明 |
|------|----------|------|
| `IDLE` | 保持 | 空闲，系统就绪 |
| `CONFIGURED` | 保持 | 初始化完成，等待启动 |
| `HOME` | 保持 | 末端移动到零点位置 |
| `BOARD_SCAN` | board | 识别棋盘棋子布局 |
| `AI_CALCULATE` | board | AI 选择最佳落子 |
| `PICK_PIECE` | end | 移动到棋盘外棋子位置吸取 |
| `PLACE_PIECE` | end | 移动到目标棋盘格放置 |
| `WAIT_USER` | board | 监控等待用户落子 |
| `GAME_OVER` | 保持 | 游戏结束，回零 |
| `PAUSED` | 保持 | 违规暂停/等待棋子 |

---

### 3.3 TicTacToeAI — AI决策引擎

**位置**: 第 228 行  
**算法**: 贪心评分 (Greedy Scoring)

#### 评分体系

```mermaid
flowchart TD
    START([候选空位]) --> WIN{己方落此能赢?}
    WIN -->|是| S100[得分: 100]
    WIN -->|否| BLOCK{对手落此能赢?}
    BLOCK -->|是| S90[得分: 90]
    BLOCK -->|否| FORK{己方叉子 ≥ 2?}
    FORK -->|是| ADD50[+50 分]
    FORK -->|否| BFORK{阻挡对手叉子?}
    BFORK -->|是| ADD30[+30 分]
    ADD50 --> POS
    BFORK --> POS
    ADD30 --> POS
    POS{POS位置} -->|中心 1,1| ADD10[+10 分]
    POS -->|四角| ADD5[+5 分]
    POS -->|四边| ADD2[+2 分]
    S100 --> DONE([返回总分])
    S90 --> DONE
    ADD10 --> DONE
    ADD5 --> DONE
    ADD2 --> DONE
```

#### 三级难度

| 难度 | 策略 | 胜率特征 |
|------|------|----------|
| **新手** (beginner) | 60% 随机 + 40% 简单贪心 | 故意放水 |
| **简单** (easy) | 基础贪心（检测赢/防，忽略叉子） | 中等水平 |
| **困难** (hard) | 完整贪心（赢>防>叉子>位置） | 接近最优 |

#### 关键算法：可能获胜线路计数

```
可能获胜线路 = 该线路上全为(空/己方棋子) 且 至少有一个己方棋子

示例：
  [1, 1, 0]  → 己方有 1 条可能胜线（第一行）
  [1, 0, 2]  → 己方无胜线（被2阻挡）
  [1, 1, 0]  在同一行 + 同一列各有一个 [1, 0, 1] → 己方有 2 条可能胜线 = 叉子！
```

---

### 3.4 VisionSystem — 视觉子系统

**位置**: 第 471 行  
**核心职责**: 图像采集 → 去畸变 → 颜色分割 → 坐标变换 → 结果输出

#### 图像处理流水线

```mermaid
flowchart LR
    subgraph 采集
        A[原始帧 BGR] --> B[去畸变 cv2.remap]
    end

    subgraph 坐标系建立
        C[检测3个蓝色圆片]
        C --> D{3个蓝点?}
        D -->|是| E[判断原点/X/Y轴]
        E --> F[计算仿射矩阵]
        F --> G[锁定蓝点缓存]
        D -->|否| H[使用缓存坐标]
    end

    subgraph 棋盘模式
        I[检测绿色棋子] --> J[像素→世界坐标]
        K[检测紫色棋子] --> J
        J --> L[判断所在棋盘格]
        L --> M[稳定性滤波30帧]
        M --> N[输出稳定棋盘]
    end

    subgraph 末端模式
        O[检测红色圆片] --> P[像素→世界坐标]
        P --> Q[视差校正]
        Q --> R[+ 固定偏置]
        R --> S[输出末端世界坐标]
    end

    B --> C
    B --> I
    B --> K
    B --> O
```

#### 坐标变换链

```
像素坐标 (px, py)
    │  cv2.transform(pts, affine_matrix)
    ▼
世界坐标 (wx_m, wy_m)  ─── 测量值
    │  correct_parallax(wx, wy)
    ▼
世界坐标 (wx_t, wy_t)  ─── 校正值
    │  + END_EFFECTOR_OFFSET
    ▼
世界坐标 (wx_e, wy_e)  ─── 末端实际位置
```

#### 视差校正原理（小孔成像）

```
                    相机光心
                       │
                  ┌────┴────┐
                  │  H      │  H = 相机高度
                  │         │
              ┌───┴───┐     │
              │ 红色  │     │  h = 末端圆片高度
              │ 圆片  │     │
              └───┬───┘     │
                  │  H-h    │
        ┌─────────┴─────────┘
        │    棋盘平面       │
        └───────────────────┘

校正公式: w_true = w_measured × (H-h)/H + w_center × h/H
```

#### 稳定性滤波

```
帧1: [0,0,0; 0,1,0; 0,0,0]  → counter = 1
帧2: [0,0,0; 0,1,0; 0,0,0]  → counter = 2  (相同)
帧3: [0,0,0; 0,1,0; 0,0,0]  → counter = 3  (相同)
...持续相同...
帧30:[0,0,0; 0,1,0; 0,0,0] → counter = 30 → 确认输出！

帧N: [0,0,0; 0,0,0; 0,1,0] → counter = 0  (变化，重置计数)
```

---

### 3.5 SerialManager — 串口通信

**位置**: 第 1298 行  

#### 指令协议

```
格式: [命令1-2字符][可选参数]#

方向控制:
  FX#  → X轴正方向    BX# → X轴反方向
  FY#  → Y轴正方向    BY# → Y轴反方向

速度控制:
  VX900# → 设置X轴速度900
  VY400# → 设置Y轴速度400

启停控制:
  SX#  → X轴启动     TX# → X轴停止
  SY#  → Y轴启动     TY# → Y轴停止

使能控制:
  EX#  → X轴使能     LX# → X轴失能
  EY#  → Y轴使能     LY# → Y轴失能

吸盘控制:
  PU#  → 吸起        PD# → 放下
```

#### 线程模型

```mermaid
sequenceDiagram
    participant Main as 主线程
    participant Serial as SerialManager
    participant HW as 下位机

    Main->>Serial: send("VX900#")
    Serial->>HW: write(b"VX900#")
    HW-->>Serial: 应答数据
    Serial->>Serial: 存入 received_data

    loop 后台读取线程
        Serial->>HW: 轮询 in_waiting
        HW-->>Serial: 数据到达
        Serial->>Serial: append(data)
    end

    Main->>Serial: get_received()
    Serial-->>Main: 返回并清空缓冲区
```

---

### 3.6 VisualServoController — 视觉伺服

**位置**: 第 1484 行  
**控制频率**: 5Hz (200ms/周期)  
**控制策略**: 比例控制 + 自适应降速

#### 伺服控制循环

```mermaid
flowchart TD
    START([开始移动]) --> EN[使能电机]
    EN --> LOOP{未停止 且 未到达}
    
    LOOP -->|是| GET[获取末端世界坐标]
    GET -->|无| WAIT[sleep 50ms]
    WAIT --> LOOP
    
    GET -->|有| CALC[计算误差 dx, dy, dist]
    CALC --> CHECK{dist < 1.0mm?}
    CHECK -->|是| ARRIVED[停止 → 到达]
    CHECK -->|否| SPEED{dist < 5.0mm?}
    SPEED -->|是| LOW[速度=400 低速]
    SPEED -->|否| HIGH[速度=900 默认]
    
    LOW --> CTRL_X{dx > 1mm?}
    HIGH --> CTRL_X
    CTRL_X -->|是| MOVE_X[设置方向+启动X轴]
    CTRL_X -->|否| STOP_X[停止X轴]
    
    MOVE_X --> CTRL_Y
    STOP_X --> CTRL_Y{dy > 1mm?}
    CTRL_Y -->|是| MOVE_Y[设置方向+启动Y轴]
    CTRL_Y -->|否| STOP_Y[停止Y轴]
    
    MOVE_Y --> WAIT_PERIOD[sleep补齐到200ms]
    STOP_Y --> WAIT_PERIOD
    WAIT_PERIOD --> LOOP
    
    ARRIVED --> DONE([到达目标])
```

---

### 3.7 CalibrationDialogs — 标定过程

**位置**: 第 1630 行  

#### 标定流程

```mermaid
flowchart TD
    subgraph 相机标定
        A1[打开棋盘格预览] --> A2[展示标定板不同角度]
        A2 --> A3[按空格保存有效帧]
        A3 --> A4{≥15帧?}
        A4 -->|否| A2
        A4 -->|是| A5[ESC退出 → 计算内参]
        A5 --> A6[保存 camera_calib_params.npz]
    end

    subgraph 棋盘标定
        B1[识别3个蓝色点] --> B2[建立仿射变换]
        B2 --> B3[依次点击4角: 左上→右上→右下→左下]
        B3 --> B4[推算九宫格边界]
        B4 --> B5[按 'n' 进入零点阶段]
        B5 --> B6[点击机器人末端位置]
        B6 --> B7[保存 board_grid_calib.pkl]
    end

    A6 --> B1
```

#### 四角点击 → 九宫格推算

```
点击顺序:  [0]=左上, [1]=右上, [2]=右下, [3]=左下
          ┌───────┬───────┬───────┐
   y_top→ │ (0,0) │ (0,1) │ (0,2) │
          ├───────┼───────┼───────┤
          │ (1,0) │ (1,1) │ (1,2) │  ← 中心格
          ├───────┼───────┼───────┤
y_bottom→│ (2,0) │ (2,1) │ (2,2) │
          └───────┴───────┴───────┘
          ↑               ↑
        x_left         x_right

中心格子 = 大格子 = 3×3 九宫格
每个小格 = (grid_w, grid_h) 向外扩展
```

---

### 3.8 GamepadManager — 手柄管理

**位置**: 第 1942 行  

#### 按钮映射

```mermaid
flowchart LR
    subgraph DualSense按钮
        CROSS[× Cross]
        CIRCLE[○ Circle]
        SQUARE[□ Square]
        TRIANGLE[△ Triangle]
    end

    subgraph 功能映射
        CROSS --> PICK[吸起棋子]
        CIRCLE --> REMOTE[进入遥控模式]
        SQUARE --> END[结束遥控]
        TRIANGLE --> PLACE[放下棋子]
    end

    subgraph 摇杆映射
        LJOY[左摇杆 X/Y] --> MOVE[控制XY轴移动]
    end
```

#### 状态检测

| 方法 | 触发类型 | 用途 |
|------|----------|------|
| `is_pressed(btn)` | 持续触发 | 摇杆移动控制 |
| `just_pressed(btn)` | 边缘触发（只触发一次） | 吸盘吸取/释放 |

---

### 3.9 TTTrobotApp — 主应用

**位置**: 第 2060 行  

#### 完整对局流程

```mermaid
sequenceDiagram
    participant User as 用户
    participant UI as TTTrobotApp
    participant FSM as FSM循环
    participant AI as TicTacToeAI
    participant Vis as VisionSystem
    participant Robot as 机器人

    User->>UI: 点击"启动机器人"
    UI->>FSM: 启动FSM线程

    Note over FSM: 阶段1: 回零
    FSM->>Robot: go_home()

    Note over FSM: 阶段2: 首次扫描
    FSM->>Vis: 获取稳定棋盘
    Vis-->>FSM: board_state

    opt 后手模式
        Note over FSM: 等待用户先落子
        FSM->>Vis: 监控棋盘变化
        User->>Vis: 放置棋子
        Vis-->>FSM: 检测到变化 ✓
    end

    loop 对局循环
        Note over FSM: AI计算
        FSM->>AI: get_best_move(board)
        AI-->>FSM: (row, col)

        Note over FSM: 取子
        FSM->>Vis: 获取棋盘外棋子坐标
        FSM->>Robot: move_to_position(piece)
        FSM->>Robot: suction_on()

        Note over FSM: 落子
        FSM->>Vis: 计算目标格中心
        FSM->>Robot: move_to_position(target)
        FSM->>Robot: suction_off()

        Note over FSM: 回零扫描
        FSM->>Robot: go_home()
        FSM->>Vis: 获取稳定棋盘
        Vis-->>FSM: board_state

        alt AI获胜
            FSM-->>UI: GAME_OVER
        else 用户获胜
            FSM-->>UI: GAME_OVER
        else 平局
            FSM-->>UI: GAME_OVER
        else 继续
            Note over FSM: 等待用户落子
            User->>Vis: 放置棋子
            Vis-->>FSM: 检测合规 ✓
            Note over FSM: 回零扫描继续
        end
    end
```

#### 用户操作违规检测

```mermaid
flowchart TD
    START([棋盘状态变化]) --> DIFF[计算 new - old 差值]
    DIFF --> MOD{有覆盖?}
    MOD -->|是| ERR1[❌ 覆盖已有棋子]
    MOD -->|否| MULTI{新增>1个?}
    MULTI -->|是| ERR2[❌ 一次放置多个]
    MULTI -->|否| REMOVE{有拿走?}
    REMOVE -->|拿走+无放| ERR3[❌ 拿走棋子]
    REMOVE -->|拿走+有放| ERR4[❌ 移动棋子]
    REMOVE -->|仅有新增1个| COLOR{颜色正确?}
    COLOR -->|机器人方| ERR5[❌ 颜色错误]
    COLOR -->|用户方| OK[✅ 操作合规]
```

---

### 3.10 DebugWindow — 调试窗口

**位置**: 第 2996 行  

| 标签页 | 功能 |
|--------|------|
| 移动到棋盘格 | 一键移动到 (0,0)~(2,2) 任意格中心 |
| XY轴控制 | 独立控制每轴方向(正/反)、速度(滑条)、使能 |
| 吸盘/其他 | 吸起/放下 + 自定义世界坐标移动 |
| 手柄调试 | 连接状态、摇杆十字可视化、按钮高亮 + 遥控开关 |

---

### 3.11 HSVAdjustWindow — HSV调参窗口

**位置**: 第 3383 行  

```mermaid
flowchart LR
    subgraph UI
        TAB[颜色标签页] --> SLIDER[HSV滑动条]
        TAB --> RADIO[预览颜色选择]
    end

    SLIDER -->|即时写入| CONFIG[Config.HSV]
    CONFIG -->|15fps读取| DETECT[detect_circle_centroid]
    DETECT --> MASK[蒙版预览]
    DETECT --> IMG[标注预览]

    SAVE[保存按钮] -->|序列化| JSON[HSV_PARAMS.JSON]
    LOAD[加载按钮] -->|反序列化| CONFIG
```

---

## 4. 核心算法

### 4.1 贪心评分决策

```
输入: board[3×3], player(1或2)
输出: 最佳落子位置 (row, col)

对每个空位 (r, c):
    score = 0
    
    // 1. 检查直接获胜
    若 board[r][c]=player 后 player 获胜:
        → 返回 100 分
    
    // 2. 检查阻挡对手
    若 board[r][c]=opponent 后 opponent 获胜:
        → 返回 90 分
    
    // 3. 检查叉子
    若 player 可能获胜线路 ≥ 2:
        score += 50
    
    // 4. 检查阻挡叉子
    若 opponent 可能获胜线路 ≥ 2:
        score += 30
    
    // 5. 位置分
    若 (r,c) 是中心(1,1): score += 10
    若是四角:           score += 5
    若是四边:           score += 2

选择最高分位置(平分时随机)
```

### 4.2 三点确定坐标系

```
输入: 三个无序的蓝色点像素坐标
输出: (原点O, X轴点, Y轴点)

步骤:
  1. 计算三对向量的点积绝对值
  2. 点积最小的一对 → 最接近垂直 → 公共点是原点O
  3. 剩余两点中:
     与O的向量在像素Y方向投影更大 → Y轴点
     与O的向量在像素X方向投影更大 → X轴点
```

### 4.3 视觉伺服控制

```
输入: 目标世界坐标 (tx, ty)
输出: 机器人到达目标

循环(5Hz):
    (cx, cy) = 获取末端世界坐标()
    dx = tx - cx
    dy = ty - cy
    dist = √(dx² + dy²)
    
    if dist < STOP_TOLERANCE(1.0mm):
        停止 → 到达
    
    speed = LOW_SPEED(400) if dist < APPROACH_DISTANCE(5.0mm) 
            else DEFAULT_SPEED(900)
    
    X轴: dx > 0 → 正方向, |dx| > 容差 → 启动, 否则 → 停止
    Y轴: dy > 0 → 正方向, |dy| > 容差 → 启动, 否则 → 停止
    
    sleep(200ms - elapsed)
```

---

## 5. 坐标系统

### 5.1 坐标系定义

```
世界坐标系 (mm):
    O(0,0) ────→ X (140mm)
    │
    │
    ▼
    Y (95mm)

像素坐标系 (px):
    (0,0) ────→ u (FRAME_WIDTH=1280)
    │
    │
    ▼
    v (FRAME_HEIGHT=720)
```

### 5.2 坐标变换矩阵

| 变换 | 方向 | 矩阵 | 计算方式 |
|------|------|------|----------|
| `affine_matrix` | 像素 → 世界 | 2×3 | `cv2.getAffineTransform(src_pix, WORLD_POINTS)` |
| `affine_matrix_inv` | 世界 → 像素 | 2×3 | `cv2.getAffineTransform(WORLD_POINTS, src_pix)` |
| 去畸变映射 | 畸变 → 校正 | mapx/mapy | `cv2.initUndistortRectifyMap()` |

### 5.3 棋盘格坐标

```
grid_cells[row][col] = (x_min, x_max, y_min, y_max)

格子布局（从左上角开始）:
  row=0: (0,0) (0,1) (0,2)
  row=1: (1,0) (1,1) (1,2)
  row=2: (2,0) (2,1) (2,2)

中心坐标 = ((x_min+x_max)/2, (y_min+y_max)/2)
```

---

## 6. 串口指令协议

### 指令格式

```
[命令字母1-2][可选数字参数]#

命令字母:
  E/L  → 使能/失能
  F/B  → 正方向/反方向
  V    → 速度设置
  S/T  → 启动/停止
  P    → 吸盘控制

轴标识:
  X → X轴
  Y → Y轴
  U → 吸盘 (PU吸起/PD放下)
```

### 指令清单

| 指令 | 功能 | 响应 |
|------|------|------|
| `EX#` | X轴使能 | - |
| `EY#` | Y轴使能 | - |
| `LX#` | X轴失能 | - |
| `LY#` | Y轴失能 | - |
| `FX#` | X轴正方向 | - |
| `BX#` | X轴反方向 | - |
| `FY#` | Y轴正方向 | - |
| `BY#` | Y轴反方向 | - |
| `VX<0-1000>#` | 设置X轴速度 | - |
| `VY<0-1000>#` | 设置Y轴速度 | - |
| `SX#` | X轴启动 | - |
| `SY#` | Y轴启动 | - |
| `TX#` | X轴停止 | - |
| `TY#` | Y轴停止 | - |
| `PU#` | 吸盘吸起 | - |
| `PD#` | 吸盘放下 | - |

---

## 附录

### A. 文件清单

| 文件 | 格式 | 用途 |
|------|------|------|
| `camera_calib_params.npz` | NumPy npz | 相机内参、畸变系数、优化内参、ROI |
| `board_grid_calib.pkl` | Pickle | 九宫格边界、零点坐标、相机高度 |
| `grid_centers.txt` | 文本 | 九宫格中心坐标（可读） |
| `system_init_state.pkl` | Pickle | 综合初始化快照 |
| `hsv_params.json` | JSON | HSV颜色阈值参数 |

### B. 环境依赖

```
python >= 3.7
opencv-python (cv2)
numpy
pillow (PIL)
pyserial
pygame
tkinter (内置)
```

### C. 启动方式

```bash
python TTTrobot.py
```

1. **首次使用**: 相机标定 → 棋盘标定 → 零点标定
2. **后续使用**: 打开串口 → 选择先后手 → 启动机器人
3. **调试**: HSV参数窗口 / 机器人调试窗口
