#!/usr/bin/env python3
"""
Intel RealSense D435i 实时可视化预览脚本
支持 RGB 彩色图、深度图、红外图（左/右）同时显示
支持指定相机序列号（多相机场景）
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import argparse


def list_realsense_cameras():
    """列出可用的 RealSense 相机"""
    print("正在扫描可用 RealSense 相机...")
    ctx = rs.context()
    devices = ctx.query_devices()
    available = []
    for i, dev in enumerate(devices):
        serial = dev.get_info(rs.camera_info.serial_number)
        name = dev.get_info(rs.camera_info.name)
        print(f"  索引 {i}: {name} (序列号: {serial})")
        available.append(serial)
    if not available:
        print("  ⚠️ 未检测到 RealSense 相机")
    return available


def open_realsense_camera(serial=None, width=640, height=480, fps=30, enable_depth=True, enable_ir=True):
    """
    打开 RealSense 相机并配置流

    Args:
        serial: 相机序列号，None 则使用第一个可用相机
        width: 图像宽度
        height: 图像高度
        fps: 帧率
        enable_depth: 是否启用深度流
        enable_ir: 是否启用红外流
    """
    pipeline = rs.pipeline()
    config = rs.config()

    # 如果指定了序列号
    if serial:
        config.enable_device(serial)

    # 配置彩色流 (RGB)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    # 配置深度流
    if enable_depth:
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

    # 配置红外流（左/右）
    if enable_ir:
        config.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)  # 左红外
        config.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)  # 右红外

    # 启动管道
    profile = pipeline.start(config)

    # 获取彩色传感器并打印信息
    color_profile = profile.get_stream(rs.stream.color)
    color_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()

    print(f"\n✅ RealSense 相机已打开")
    if serial:
        print(f"   序列号: {serial}")
    print(f"   彩色分辨率: {color_intrinsics.width}x{color_intrinsics.height}")
    print(f"   彩色内参: fx={color_intrinsics.fx:.2f}, fy={color_intrinsics.fy:.2f}, cx={color_intrinsics.ppx:.2f}, cy={color_intrinsics.ppy:.2f}")

    if enable_depth:
        depth_profile = profile.get_stream(rs.stream.depth)
        depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
        print(f"   深度分辨率: {depth_intrinsics.width}x{depth_intrinsics.height}")

        # 获取深度比例 (meters per unit)
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        print(f"   深度比例: {depth_scale:.6f} 米/单位")

    return pipeline, profile


def colorize_depth(depth_frame, colormap=cv2.COLORMAP_JET):
    """将深度图转换为彩色可视化图像"""
    # 转换为 numpy 数组
    depth_image = np.asanyarray(depth_frame.get_data())

    # 归一化到 0-255 用于显示
    depth_colormap = cv2.applyColorMap(
        cv2.convertScaleAbs(depth_image, alpha=0.03),  # alpha 控制深度范围
        colormap
    )
    return depth_colormap, depth_image


def create_combined_view(color_image, depth_colormap, ir_left, ir_right, display_mode="grid"):
    """
    创建组合视图

    Args:
        display_mode: "grid" (2x2网格), "horizontal" (水平排列), "vertical" (垂直排列), "color_only" (仅彩色)
    """
    if display_mode == "color_only":
        return color_image

    # 确保所有图像尺寸一致
    h, w = color_image.shape[:2]
    depth_colormap = cv2.resize(depth_colormap, (w, h))

    if ir_left is not None:
        ir_left = cv2.resize(ir_left, (w, h))
        # 单通道转3通道
        if len(ir_left.shape) == 2:
            ir_left = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)

    if ir_right is not None:
        ir_right = cv2.resize(ir_right, (w, h))
        if len(ir_right.shape) == 2:
            ir_right = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)

    if display_mode == "grid":
        # 2x2 网格布局
        top_row = np.hstack([color_image, depth_colormap])
        if ir_left is not None and ir_right is not None:
            bottom_row = np.hstack([ir_left, ir_right])
            combined = np.vstack([top_row, bottom_row])
        else:
            combined = top_row

    elif display_mode == "horizontal":
        # 水平排列
        images = [color_image, depth_colormap]
        if ir_left is not None:
            images.append(ir_left)
        if ir_right is not None:
            images.append(ir_right)
        combined = np.hstack(images)

    elif display_mode == "vertical":
        # 垂直排列
        images = [color_image, depth_colormap]
        if ir_left is not None:
            images.append(ir_left)
        if ir_right is not None:
            images.append(ir_right)
        combined = np.vstack(images)

    else:
        combined = color_image

    return combined


def add_info_overlay(image, text, position=(10, 30), font_scale=0.6, color=(0, 255, 0)):
    """添加信息覆盖层"""
    h, w = image.shape[:2]
    overlay = image.copy()

    # 半透明黑色背景条
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)

    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, color, 2)
    return image


def main():
    parser = argparse.ArgumentParser(description='Intel RealSense D435i 实时可视化预览')
    parser.add_argument('--serial', '-s', default=None,
                        help='相机序列号 (默认: 第一个可用相机)')
    parser.add_argument('--width', '-w', type=int, default=640,
                        help='图像宽度 (默认: 640)')
    parser.add_argument('--height', '-he', type=int, default=480,
                        help='图像高度 (默认: 480)')
    parser.add_argument('--fps', '-f', type=int, default=30,
                        help='帧率 (默认: 30)')
    parser.add_argument('--no-depth', action='store_true',
                        help='禁用深度流')
    parser.add_argument('--no-ir', action='store_true',
                        help='禁用红外流')
    parser.add_argument('--mode', '-m', default='grid',
                        choices=['grid', 'horizontal', 'vertical', 'color_only'],
                        help='显示模式: grid(网格), horizontal(水平), vertical(垂直), color_only(仅彩色)')
    parser.add_argument('--colormap', '-c', default='jet',
                        choices=['jet', 'hot', 'cool', 'spring', 'autumn'],
                        help='深度图配色方案')
    parser.add_argument('--list', '-l', action='store_true',
                        help='列出可用相机后退出')
    parser.add_argument('--align', '-a', action='store_true',
                        help='对齐深度图到彩色图')
    parser.add_argument('--save-pointcloud', '-p', action='store_true',
                        help='保存点云数据 (按 P 键)')

    args = parser.parse_args()

    # 列出相机
    if args.list:
        list_realsense_cameras()
        return

    # 颜色映射表
    colormap_dict = {
        'jet': cv2.COLORMAP_JET,
        'hot': cv2.COLORMAP_HOT,
        'cool': cv2.COLORMAP_COOL,
        'spring': cv2.COLORMAP_SPRING,
        'autumn': cv2.COLORMAP_AUTUMN
    }
    colormap = colormap_dict.get(args.colormap, cv2.COLORMAP_JET)

    # 打开相机
    enable_depth = not args.no_depth
    enable_ir = not args.no_ir

    try:
        pipeline, profile = open_realsense_camera(
            serial=args.serial,
            width=args.width,
            height=args.height,
            fps=args.fps,
            enable_depth=enable_depth,
            enable_ir=enable_ir
        )
    except Exception as e:
        print(f"❌ 打开相机失败: {e}")
        return

    # 对齐对象（深度对齐到彩色）
    align = None
    if args.align and enable_depth:
        align = rs.align(rs.stream.color)
        print("   深度对齐到彩色: 已启用")

    # 创建窗口
    window_name = "RealSense Viewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    frame_count = 0
    screenshot_count = 0
    pointcloud_count = 0

    # 点云处理对象
    pc = rs.pointcloud() if args.save_pointcloud else None

    try:
        print("\n🎮 控制说明:")
        print("   q / ESC - 退出")
        print("   s - 保存截图")
        print("   p - 保存点云 (如果启用)")
        print("   1/2/3/4 - 切换显示模式 (网格/水平/垂直/仅彩色)")
        print("   c - 切换深度配色\n")

        display_mode = args.mode
        current_colormap_idx = list(colormap_dict.keys()).index(args.colormap)
        colormap_names = list(colormap_dict.keys())

        while True:
            # 等待帧
            frames = pipeline.wait_for_frames()

            # 对齐帧
            if align:
                frames = align.process(frames)

            frame_count += 1

            # 获取彩色帧
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color_image = np.asanyarray(color_frame.get_data())

            # 获取深度帧
            depth_colormap = None
            depth_frame = None
            if enable_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_colormap, _ = colorize_depth(depth_frame, colormap)

            # 获取红外帧
            ir_left = None
            ir_right = None
            if enable_ir:
                ir_left_frame = frames.get_infrared_frame(1)
                ir_right_frame = frames.get_infrared_frame(2)
                if ir_left_frame:
                    ir_left = np.asanyarray(ir_left_frame.get_data())
                if ir_right_frame:
                    ir_right = np.asanyarray(ir_right_frame.get_data())

            # 创建组合视图
            if depth_colormap is None:
                depth_colormap = np.zeros_like(color_image)

            display = create_combined_view(
                color_image, depth_colormap, ir_left, ir_right, 
                display_mode=display_mode
            )

            # 添加信息覆盖
            info_text = f"RealSense | {args.width}x{args.height} | Frame: {frame_count} | Mode: {display_mode} | Map: {colormap_names[current_colormap_idx]}"
            display = add_info_overlay(display, info_text)

            # 添加深度信息（如果有）
            if depth_frame:
                # 获取中心点深度
                center_x = args.width // 2
                center_y = args.height // 2
                # 注意：对于组合视图，需要映射坐标
                if display_mode == "grid":
                    # 在网格模式下，深度图在右上角
                    pass

                depth_value = depth_frame.get_distance(center_x, center_y)
                depth_text = f"Center Depth: {depth_value:.3f}m"
                cv2.putText(display, depth_text, (10, 65), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # q 或 ESC
                break

            elif key == ord('s'):  # 截图
                screenshot_count += 1
                filename = f"rs_screenshot_{screenshot_count:03d}.png"
                cv2.imwrite(filename, display)
                # 同时保存原始彩色图
                cv2.imwrite(f"rs_color_{screenshot_count:03d}.png", color_image)
                if depth_frame:
                    # 保存原始深度图 (16位 PNG)
                    depth_raw = np.asanyarray(depth_frame.get_data())
                    cv2.imwrite(f"rs_depth_{screenshot_count:03d}.png", depth_raw)
                print(f"📸 截图已保存: {filename}")

            elif key == ord('p') and pc:  # 保存点云
                if depth_frame and color_frame:
                    pointcloud_count += 1
                    pc.map_to(color_frame)
                    points = pc.calculate(depth_frame)

                    # 保存为 PLY 文件
                    filename = f"pointcloud_{pointcloud_count:03d}.ply"
                    points.export_to_ply(filename, color_frame)
                    print(f"☁️  点云已保存: {filename}")

            elif key == ord('1'):
                display_mode = "grid"
                cv2.resizeWindow(window_name, 1280, 720)
            elif key == ord('2'):
                display_mode = "horizontal"
                cv2.resizeWindow(window_name, 2560, 480)
            elif key == ord('3'):
                display_mode = "vertical"
                cv2.resizeWindow(window_name, 640, 960)
            elif key == ord('4'):
                display_mode = "color_only"
                cv2.resizeWindow(window_name, 640, 480)

            elif key == ord('c'):  # 切换配色
                current_colormap_idx = (current_colormap_idx + 1) % len(colormap_names)
                colormap = colormap_dict[colormap_names[current_colormap_idx]]

    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"\n❌ 运行时错误: {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\n✅ 已关闭相机，共显示 {frame_count} 帧")
        print(f"   保存截图: {screenshot_count} 张")
        if pc:
            print(f"   保存点云: {pointcloud_count} 个")


if __name__ == "__main__":
    main()