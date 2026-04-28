#!/usr/bin/env python3
"""
OpenCV 相机实时预览脚本
支持指定相机设备路径（如 /dev/video4）
"""

import cv2
import argparse


def list_cameras():
   """列出可用的相机设备"""
   print("正在扫描可用相机...")
   available = []
   for i in range(10):
       cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
       if cap.isOpened():
           name = cap.getBackendName()
           print(f"  索引 {i}: {name}")
           available.append(i)
           cap.release()
   return available


def open_camera(device_path="/dev/video4", width=640, height=480, fps=30):
    import os

    # 如果是符号链接，解析真实路径
    if isinstance(device_path, str):
        # 解析符号链接（如 /dev/cam_top -> /dev/video1）
        real_path = os.path.realpath(device_path)

        # 支持 /dev/videoX
        if real_path.startswith("/dev/video"):
            idx = int(real_path.replace("/dev/video", ""))
        else:
            raise RuntimeError(f"无法识别的相机路径: {real_path}")
    else:
        idx = int(device_path)

    # 使用 V4L2 后端打开
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开相机: {device_path}")

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # 设置 YUYV 格式
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('Y', 'U', 'Y', 'V'))

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\n✅ 相机已打开: {device_path} (-> {real_path})")
    print(f"   索引: {idx}")
    print(f"   分辨率: {actual_width}x{actual_height}")
    print(f"   帧率: {actual_fps}")

    return cap


def main():
   parser = argparse.ArgumentParser(description='OpenCV 相机实时预览')
   parser.add_argument('--device', '-d', default='/dev/', 
                       help='相机设备路径，如 /dev/video4 或索引 0 (默认: /dev/video4)')
   parser.add_argument('--width', '-w', type=int, default=640, 
                       help='宽度 (默认: 640)')
   parser.add_argument('--height', '-he', type=int, default=480, 
                       help='高度 (默认: 480)')
   parser.add_argument('--fps', '-f', type=int, default=30, 
                       help='帧率 (默认: 30)')
   parser.add_argument('--list', '-l', action='store_true', 
                       help='列出可用相机后退出')
   
   args = parser.parse_args()
   
   if args.list:
       list_cameras()
       return
   
   cap = open_camera(args.device, args.width, args.height, args.fps)
   
   window_name = f"Camera Preview - {args.device}"
   cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
   
   frame_count = 0
   screenshot_count = 0
   
   try:
       while True:
           ret, frame = cap.read()
           if not ret:
               print("⚠️  帧读取失败，尝试重连...")
               cv2.waitKey(100)
               continue
           
           frame_count += 1
           
           # 添加信息 overlay
           display = frame.copy()
           h, w = display.shape[:2]
           
           # 半透明黑色背景条
           overlay = display.copy()
           cv2.rectangle(overlay, (0, 0), (w, 35), (0, 0, 0), -1)
           cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
           
           # 文字信息
           info_text = f"{w}x{h} | Frame: {frame_count} | Press 'q' quit, 's' save"
           cv2.putText(display, info_text, (10, 25), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
           
           cv2.imshow(window_name, display)
           
           key = cv2.waitKey(1) & 0xFF
           
           if key == ord('q') or key == 27:  # q 或 ESC
               break
           elif key == ord('s'):  # 截图
               screenshot_count += 1
               filename = f"screenshot_{screenshot_count:03d}.png"
               cv2.imwrite(filename, frame)
               print(f"📸 截图已保存: {filename}")
               
   except KeyboardInterrupt:
       print("\n用户中断")
   finally:
       cap.release()
       cv2.destroyAllWindows()
       print(f"\n✅ 已关闭相机，共显示 {frame_count} 帧")


if __name__ == "__main__":
   main()