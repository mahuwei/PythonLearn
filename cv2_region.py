import cv2
import json
import os
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

"""
交互式地面投影工具 (方法A: 平面单应性 Homography)

功能概述:
1. 鼠标左键点击采集地面参考点 (图像像素坐标)。
2. 按键 w 输入每个点的世界坐标 (X,Y)，假设地面 Z=0，计算单应性 H (image -> world)。
3. 按键 s 保存 homography.json；按键 l 加载已有单应性。
4. 按键 r 重置所有点与单应性。
5. 拖拽鼠标绘制一个矩形框，释放后自动计算底边三个点(左/中/右)的地面投影并显示。
6. 窗口中实时显示操作提示与当前状态。

使用步骤:
1) 启动脚本后，左键点击 >=4 个地面共面参考点。
2) 按 w 键，根据提示在终端输入对应世界坐标 (单位可自定: 米等)。
   - 输入格式: X Y (用空格分隔)。
   - 若直接回车空行，则自动使用递增默认值 (i, 0)。
3) 成功计算后状态栏显示 [H ready]。
4) 在图像中按住左键拖动绘制一个目标框，松开左键后计算底边三个点的地面投影 (X,Y)。
5) 按 s 保存单应性；下次可按 l 直接加载复用。
6) 按 r 重置重新标定；按 ESC 或 q 退出。

注意:
- 点越多可用 cv2.findHomography 做鲁棒估计 (RANSAC)；这里使用默认方法。
- 世界坐标请保证与实际地面布局一致，以获得正确尺度。
- 已做简单防错处理，但仍需用户规范操作。
"""


WINDOW_NAME = "Ground Projection Homography"
H_FILE = "homography.json"

img_path = "R-C.jpg"  # 可替换为实际图片路径
img_path = "D1.jpg"  # 可替换为实际图片路径
if not os.path.exists(img_path):
    # 如果默认图片不存在，可提示用户或使用黑底图
    print(f"[WARN] 未找到图片 {img_path}，使用空白画布。")
    base_img = np.zeros((720, 1280, 3), dtype=np.uint8)
else:
    base_img = cv2.imread(img_path)
    if base_img is None:
        print(f"[WARN] 读取图片失败 {img_path}，使用空白画布。")
        base_img = np.zeros((720, 1280, 3), dtype=np.uint8)

display_img = base_img.copy()

# 状态变量
img_points = []  # [(u,v), ...]
world_points = []  # [(X,Y), ...] 与 img_points 一一对应
homography = None  # image->world 3x3
use_ransac = False  # 是否使用RANSAC估计单应性
reproj_error_mean = None  # 平均重投影误差
birdview_scale = None  # 鸟瞰图缩放比例(像素/世界单位)
birdview_margin = 10  # 鸟瞰图边界留白像素
birdview_size = None  # (w,h) 缓存
dragging = False
box_start = None
box_end = None
last_box_world = []  # 保存最近一次投影结果 [(X,Y), ...]

monitor_mode = False  # 是否正在采集监控区域
monitor_img_pts = []  # 区域顶点（图像坐标）
monitor_world_pts = []  # 区域顶点（世界坐标）
MONITOR_COLOR = (0, 0, 255)  # 区域边框颜色
MONITOR_FILL_ALPHA = 70  # 填充透明度 (0-255)

last_box_world = []  # 保存最近一次投影结果 [(X,Y), ...]
box_in_state = None  # 'in' | 'partial' | 'out' 或 None


def _point_on_segment(px, py, x1, y1, x2, y2, eps=1e-6):
    # 点到线段的最短距离是否近似为0（包含边界）
    vx, vy = x2 - x1, y2 - y1
    wx, wy = px - x1, py - y1
    c1 = vx * wx + vy * wy
    c2 = (-vx) * (px - x2) + (-vy) * (py - y2)
    if c1 < 0 or c2 < 0:
        # 距两端点的距离
        d1 = (px - x1) ** 2 + (py - y1) ** 2
        d2 = (px - x2) ** 2 + (py - y2) ** 2
        return d1 <= eps or d2 <= eps
    # 投影到线段的距离
    seg_len2 = vx * vx + vy * vy + 1e-12
    t = c1 / seg_len2
    projx = x1 + t * vx
    projy = y1 + t * vy
    dist2 = (px - projx) ** 2 + (py - projy) ** 2
    return dist2 <= eps


def point_in_polygon_world(pt, poly):
    """射线法判断点是否在世界坐标多边形内（含边界）。"""
    if not poly or len(poly) < 3:
        return False
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        # 边界判定
        if _point_on_segment(x, y, x1, y1, x2, y2):
            return True
        # 射线与边是否相交
        cond = (y1 > y) != (y2 > y)
        if cond:
            x_int = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x_int >= x:
                inside = not inside
    return inside


def draw_monitor_region():
    """在 display_img 上绘制监控区域（半透明填充 + 边）。"""
    if not monitor_world_pts or not monitor_img_pts:
        return
    if len(monitor_img_pts) < 3:
        return
    poly = np.array(monitor_img_pts, dtype=np.int32)
    overlay = display_img.copy()
    cv2.fillPoly(overlay, [poly], MONITOR_COLOR)
    # 叠加透明度
    cv2.addWeighted(
        overlay,
        MONITOR_FILL_ALPHA / 255.0,
        display_img,
        1 - MONITOR_FILL_ALPHA / 255.0,
        0,
        display_img,
    )
    cv2.polylines(display_img, [poly], True, MONITOR_COLOR, 2)


# 中文字体路径探测 (Windows 常见字体)
DEFAULT_FONT_PATH = None
if PIL_AVAILABLE:
    font_candidates = [
        r"C:\\Windows\\Fonts\\msyh.ttc",  # 微软雅黑
        r"C:\\Windows\\Fonts\\msyh.ttf",
        r"C:\\Windows\\Fonts\\simhei.ttf",  # 黑体
        r"C:\\Windows\\Fonts\\simsun.ttc",  # 宋体
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            DEFAULT_FONT_PATH = fp
            break


def draw_text_lines_cn(image, lines, x, y, dy=22, font_size=18, color=(255, 255, 255)):
    """
    在给定 BGR 图像上绘制多行中文文本。若 Pillow 不可用或无字体，回退到 cv2.putText。
    """
    if not lines:
        return image
    if PIL_AVAILABLE and DEFAULT_FONT_PATH and os.path.exists(DEFAULT_FONT_PATH):
        try:
            from PIL import Image, ImageDraw, ImageFont  # ensure symbols are bound

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)
            try:
                font = ImageFont.truetype(DEFAULT_FONT_PATH, font_size)
            except Exception:
                font = ImageFont.load_default()
            yy = y
            for line in lines:
                draw.text((x, yy), line, font=font, fill=(color[2], color[1], color[0]))
                yy += dy
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            image[:] = bgr
            return image
        except Exception:
            # Fallback to cv2 if Pillow drawing fails for any reason
            pass
    else:
        # 回退: 用 cv2.putText (仅能正确显示英文/数字)
        yy = y
        for line in lines:
            cv2.putText(
                image,
                line,
                (x, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )
            yy += dy
        return image


def draw_status():
    global display_img
    overlay = display_img.copy()
    h, w = overlay.shape[:2]
    panel_h = 180
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, display_img, 0.35, 0, display_img)

    status_lines = []
    status_lines.append(
        "[操作] 左键采点 | w 输入世界点 | s 保存 | l 加载 | r 重置 | 拖框 | a 区域 | 右键结束 | b 鸟瞰 | q/ESC 退出"
    )
    status_lines.append(f"[点数] {len(img_points)}")
    if homography is not None:
        method = "RANSAC" if use_ransac else "Direct"
        err_txt = (
            f" | Err={reproj_error_mean:.3f}" if reproj_error_mean is not None else ""
        )
        status_lines.append(f"[H] Ready ({method}){err_txt}")
    else:
        status_lines.append("[H] Not computed")
    # 框与区域状态
    if box_start and box_end:
        status_lines.append(f"[框] {box_start}->{box_end}")
    if last_box_world:
        txt = ", ".join([f"({x:.2f},{y:.2f})" for x, y in last_box_world])
        status_lines.append(f"[投影] 底边: {txt}")
    if monitor_mode:
        status_lines.append(
            f"[区域采集中] 已点 {len(monitor_img_pts)} 个顶点 (右键结束)"
        )
    elif monitor_world_pts:
        status_lines.append(f"[区域] 顶点数={len(monitor_world_pts)}")
    if box_in_state:
        state_cn = {"in": "在", "partial": "部分在", "out": "不在"}[box_in_state]
        status_lines.append(f"[框区域判定] {state_cn}监控区域")

    draw_text_lines_cn(display_img, status_lines, 10, 18, dy=22, font_size=18)

    # 采集点
    for idx, (u, v) in enumerate(img_points):
        cv2.circle(display_img, (u, v), 5, (0, 255, 255), -1)
        cv2.putText(
            display_img,
            str(idx),
            (u + 6, v - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    # 根据判定绘制框颜色
    rect_color = (0, 255, 0)
    if box_in_state == "out":
        rect_color = (0, 0, 255)
    elif box_in_state == "partial":
        rect_color = (0, 255, 255)

    # 框与底边红线
    if box_start and box_end:
        cv2.rectangle(display_img, box_start, box_end, rect_color, 2)
        x1, y1 = box_start
        x2, y2 = box_end
        bottom = max(y1, y2)
        left = min(x1, x2)
        right = max(x1, x2)
        cv2.line(display_img, (left, bottom), (right, bottom), (0, 0, 255), 2)

    # 监控区域
    draw_monitor_region()


def project_to_world(u, v):
    """使用 homography 将图像像素点转换到世界平面坐标 (X,Y)。"""
    if homography is None:
        return None
    pt = np.array([u, v, 1.0], dtype=np.float64)
    world = homography.dot(pt)
    if world[2] == 0:
        return None
    world /= world[2]
    return float(world[0]), float(world[1])


def compute_box_ground_projection():
    """计算当前框底边三个点的世界坐标 (左/中/右)，并判定是否在监控区域内。"""
    global last_box_world, box_in_state
    if homography is None or box_start is None or box_end is None:
        last_box_world = []
        box_in_state = None
        return
    x1, y1 = box_start
    x2, y2 = box_end
    bottom = max(y1, y2)
    left = min(x1, x2)
    right = max(x1, x2)
    mid = int((left + right) / 2)
    pts_img = [(left, bottom), (mid, bottom), (right, bottom)]

    world_list = []
    for u, v in pts_img:
        pw = project_to_world(u, v)
        if pw is not None:
            world_list.append(pw)
    last_box_world = world_list

    # 监控区域判定
    box_in_state = None
    if monitor_world_pts and len(monitor_world_pts) >= 3 and world_list:
        inside_cnt = sum(
            1 for p in world_list if point_in_polygon_world(p, monitor_world_pts)
        )
        if inside_cnt == len(world_list):
            box_in_state = "in"
        elif inside_cnt == 0:
            box_in_state = "out"
        else:
            box_in_state = "partial"


def mouse_callback(event, x, y, flags, param):
    global dragging, box_start, box_end, display_img
    if event == cv2.EVENT_LBUTTONDOWN:
        if monitor_mode and homography is not None:
            monitor_img_pts.append((x, y))
            pw = project_to_world(x, y)
            if pw:
                monitor_world_pts.append(pw)
        else:
            if homography is None:
                img_points.append((x, y))
            else:
                dragging = True
                box_start = (x, y)
                box_end = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE:
        if dragging and box_start is not None:
            box_end = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        if dragging:
            dragging = False
            box_end = (x, y)
            compute_box_ground_projection()
    elif event == cv2.EVENT_RBUTTONDOWN:
        # 结束监控区域采集
        if monitor_mode:
            if len(monitor_img_pts) >= 3:
                print("[INFO] 监控区域采集完成。")
            else:
                print("[WARN] 顶点不足，已丢弃。")
                monitor_img_pts.clear()
                monitor_world_pts.clear()
            set_monitor_mode(False)


def set_monitor_mode(flag: bool):
    global monitor_mode
    monitor_mode = flag
    if monitor_mode:
        print("[INFO] 进入监控区域采集模式：左键添加顶点，右键结束。")
    else:
        print("[INFO] 退出监控区域采集模式。")


def input_world_points():
    """为已采集图像点输入世界坐标并计算单应性。"""
    global world_points, homography, reproj_error_mean
    if len(img_points) < 4:
        print("[ERROR] 至少需要 4 个点。")
        return
    world_points = []
    print("请输入每个点的世界坐标 X Y (单位自定)，直接回车使用默认 (i,0)")
    for i, (u, v) in enumerate(img_points):
        while True:
            raw = input(f"Point #{i} image=({u},{v}) world X Y: ").strip()
            if raw == "":
                world_points.append((float(i), 0.0))
                break
            parts = raw.split()
            if len(parts) != 2:
                print("格式错误，重新输入。例如: 1.5 3.2 或直接回车。")
                continue
            try:
                X = float(parts[0])
                Y = float(parts[1])
                world_points.append((X, Y))
                break
            except ValueError:
                print("数值解析失败，重新输入。")
    # 计算单应性: image -> world
    img_mat = np.array(img_points, dtype=np.float64)
    world_mat = np.array(world_points, dtype=np.float64)
    method_flag = cv2.RANSAC if use_ransac else 0
    H, mask = cv2.findHomography(img_mat, world_mat, method_flag, 3.0)
    if H is None:
        print("[ERROR] 单应性计算失败。")
    else:
        homography = H
        print("[INFO] 单应性计算完成。Homography:\n", homography)
        compute_reprojection_error()


def compute_reprojection_error():
    """计算所有图像点经单应性映射到世界坐标的误差(与输入世界点对比)。"""
    global reproj_error_mean
    if homography is None or not img_points or not world_points:
        reproj_error_mean = None
        return
    img_mat = np.array(img_points, dtype=np.float64)
    world_mat = np.array(world_points, dtype=np.float64)
    ones = np.ones((img_mat.shape[0], 1))
    pts_h = np.hstack([img_mat, ones])  # (N,3)
    world_proj_h = (homography @ pts_h.T).T  # (N,3)
    # 归一化
    world_proj = world_proj_h[:, :2] / world_proj_h[:, 2:3]
    diff = world_proj - world_mat
    errs = np.linalg.norm(diff, axis=1)
    reproj_error_mean = float(errs.mean())
    print(f"[INFO] 重投影误差: 平均={reproj_error_mean:.5f}, 每点={errs}")


def save_homography():
    if homography is None:
        print("[WARN] 无单应性可保存。")
        return
    data = {
        "homography": homography.tolist(),
        "img_points": img_points,
        "world_points": world_points,
        "image": img_path,
        "use_ransac": use_ransac,
        "reproj_error_mean": reproj_error_mean,
        "birdview_scale": birdview_scale,
        "birdview_size": birdview_size,
        "birdview_margin": birdview_margin,
        "monitor_img_pts": monitor_img_pts,
        "monitor_world_pts": monitor_world_pts,
    }
    with open(H_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 已保存到 {H_FILE}")


def load_homography():
    global homography, img_points, world_points, use_ransac, reproj_error_mean, birdview_scale, birdview_size
    global monitor_img_pts, monitor_world_pts
    if not os.path.exists(H_FILE):
        print(f"[WARN] 未找到文件 {H_FILE}")
        return
    with open(H_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    homography = np.array(data.get("homography"), dtype=np.float64)
    img_points = [tuple(pt) for pt in data.get("img_points", [])]
    world_points = [tuple(pt) for pt in data.get("world_points", [])]
    use_ransac = bool(data.get("use_ransac", False))
    reproj_error_mean = data.get("reproj_error_mean", None)
    birdview_scale = data.get("birdview_scale", None)
    birdview_size = data.get("birdview_size", None)
    monitor_img_pts = [tuple(p) for p in data.get("monitor_img_pts", [])]
    monitor_world_pts = [tuple(p) for p in data.get("monitor_world_pts", [])]
    print(f"[INFO] 已加载。区域顶点={len(monitor_img_pts)}")


def reset_all():
    global homography, img_points, world_points, box_start, box_end, last_box_world
    global reproj_error_mean, birdview_scale, birdview_size
    global monitor_img_pts, monitor_world_pts, monitor_mode
    homography = None
    img_points = []
    world_points = []
    box_start = None
    box_end = None
    last_box_world = []
    reproj_error_mean = None
    birdview_scale = None
    birdview_size = None
    monitor_img_pts = []
    monitor_world_pts = []
    monitor_mode = False
    print("[INFO] 已重置。")


def remove_last_point():
    if homography is not None:
        print("[WARN] 已计算单应性后不允许撤销点。请 r 重置。")
        return
    if not img_points:
        print("[WARN] 无点可撤销。")
        return
    removed = img_points.pop()
    print(f"[INFO] 撤销点: {removed}")


def compute_birdview_params():
    """根据世界坐标点确定鸟瞰图缩放与尺寸。"""
    global birdview_scale, birdview_size
    if not world_points:
        return
    xs = [p[0] for p in world_points]
    ys = [p[1] for p in world_points]
    minx = min(xs)
    maxx = max(xs)
    miny = min(ys)
    maxy = max(ys)
    width_w = maxx - minx if maxx > minx else 1.0
    height_w = maxy - miny if maxy > miny else (width_w if width_w > 0 else 1.0)
    # 设定基础像素尺寸上限
    target_max = 800
    scale_candidate = target_max / max(width_w, height_w)
    birdview_scale = scale_candidate
    bw = int(width_w * birdview_scale) + 2 * birdview_margin
    bh = int(height_w * birdview_scale) + 2 * birdview_margin
    birdview_size = (bw, bh)


def generate_birdview(show=True):
    """生成鸟瞰图并绘制监控区域。"""
    if homography is None or not world_points:
        print("[WARN] 无法生成鸟瞰图：需先计算单应性并有世界点。")
        return None
    compute_birdview_params()
    if birdview_size is None:
        print("[WARN] 鸟瞰参数未就绪。")
        return None
    (bw, bh) = birdview_size
    xs = [p[0] for p in world_points]
    ys = [p[1] for p in world_points]
    minx = min(xs)
    miny = min(ys)
    S = np.array(
        [
            [birdview_scale, 0, -minx * birdview_scale + birdview_margin],
            [0, birdview_scale, -miny * birdview_scale + birdview_margin],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    M = S @ homography
    src_img = (
        base_img if base_img is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
    )
    bird = cv2.warpPerspective(src_img, M, (bw, bh))

    # 监控区域绘制
    if monitor_world_pts and len(monitor_world_pts) >= 3:
        poly_b = []
        for wx, wy in monitor_world_pts:
            bx = int((wx - minx) * birdview_scale + birdview_margin)
            by = int((wy - miny) * birdview_scale + birdview_margin)
            poly_b.append([bx, by])
        poly_b = np.array(poly_b, dtype=np.int32)
        overlay = bird.copy()
        cv2.fillPoly(overlay, [poly_b], MONITOR_COLOR)
        cv2.addWeighted(
            overlay,
            MONITOR_FILL_ALPHA / 255.0,
            bird,
            1 - MONITOR_FILL_ALPHA / 255.0,
            0,
            bird,
        )
        cv2.polylines(bird, [poly_b], True, MONITOR_COLOR, 2)

    # 采集点
    for (ix, iy), (wx, wy) in zip(img_points, world_points):
        bx = int((wx - minx) * birdview_scale + birdview_margin)
        by = int((wy - miny) * birdview_scale + birdview_margin)
        cv2.circle(bird, (bx, by), 5, (0, 255, 0), -1)

    # 框底边点与红线
    ground_pixels = []
    if last_box_world:
        for wx, wy in last_box_world:
            bx = int((wx - minx) * birdview_scale + birdview_margin)
            by = int((wy - miny) * birdview_scale + birdview_margin)
            ground_pixels.append((bx, by))
            cv2.circle(bird, (bx, by), 6, (0, 0, 255), -1)
        if len(ground_pixels) >= 2:
            cv2.line(bird, ground_pixels[0], ground_pixels[-1], (0, 0, 255), 2)

    if show:
        cv2.imshow("BirdView", bird)
    return bird


def main_loop():
    global display_img, base_img, use_ransac, monitor_mode
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
    while True:
        if base_img is None:
            base_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        display_img = base_img.copy()
        draw_status()
        cv2.imshow(WINDOW_NAME, display_img)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("w"):
            input_world_points()
        elif key == ord("s"):
            save_homography()
        elif key == ord("l"):
            load_homography()
        elif key == ord("r"):
            reset_all()
        elif key == ord("t"):
            use_ransac = not use_ransac
            print(f"[INFO] 切换 RANSAC={use_ransac}")
        elif key == ord("z"):
            remove_last_point()
        elif key == ord("b"):
            generate_birdview(show=True)
        elif key == ord("a"):
            if homography is None:
                print("[WARN] 需先计算 H 才能标注区域。")
            else:
                if monitor_mode:
                    # 退出采集（不强制封闭，右键更推荐）
                    set_monitor_mode(False)
                else:
                    # 开始采集，清空旧点
                    monitor_img_pts.clear()
                    monitor_world_pts.clear()
                    set_monitor_mode(True)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main_loop()
