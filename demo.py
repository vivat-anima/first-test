import sys
import os
import argparse
from pathlib import Path
import cv2
import torch
import numpy as np
import matplotlib.cm as cm
import pandas as pd
import matplotlib.pyplot as plt

# ===================== 关键路径配置（确保导入和文件访问正常）=====================
# 获取 demo 文件夹路径（utils.py 所在目录），强制加入 Python 搜索路径
demo_dir = os.path.abspath(os.path.dirname(__file__))
if demo_dir not in sys.path:
    sys.path.append(demo_dir)
# 获取项目根目录（featurematching-hyq），确保能导入 src 模块
project_root = os.path.abspath(os.path.join(demo_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

# ===================== 导入依赖（完全匹配 utils.py 定义）=====================
from src.loftr import LoFTR, default_cfg
from src.config.default import get_cfg_defaults
# 直接导入同级的 utils.py（匹配你的 utils 函数/类定义）
from utils import (
    AverageTimer,
    VideoStreamer,
    make_matching_plot_fast,
    make_matching_plot,
    frame2tensor
)

torch.set_grad_enabled(False)

"""
原始目标保持不变：
1. 连续帧特征匹配（读取 images 目录图片，当前帧 vs 前一帧）
2. 保存匹配点坐标到 Excel（mkpts0_X/Y 前一帧，mkpts1_X/Y 当前帧）
3. 生成匹配可视化图片和视频
4. 支持键盘控制（更换参考帧、调整匹配点范围）
"""

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LoFTR 特征匹配 Demo（完全适配你的 utils.py）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 权重文件：默认 demo 目录下的 outdoor.ckpt（你的文件放置位置）
    parser.add_argument('--weight', type=str, default=os.path.join(demo_dir, 'outdoor.ckpt'),
                        help="模型权重文件路径（默认 demo 目录下的 outdoor.ckpt）")
    # 输入图片目录：默认 demo/images/
    parser.add_argument('--input', type=str, default=os.path.join(demo_dir, 'images/'),
                        help='输入源：USB摄像头ID、IP摄像头URL、图片目录路径或视频文件路径')
    # 输出图片目录：默认 demo/output/
    parser.add_argument('--output_dir', type=str, default=os.path.join(demo_dir, 'output/'),
                        help='输出匹配结果图片的目录（自动创建）')
    parser.add_argument('--image_glob', type=str, nargs='+', default=['*.png', '*.jpg', '*.jpeg', '*.bmp'],
                        help='图片目录模式匹配（默认支持常见图片格式）')
    parser.add_argument('--skip', type=int, default=1,
                        help='输入为视频/目录时，跳过的帧数')
    parser.add_argument('--max_length', type=int, default=1000000,
                        help='最大处理帧数（防止无限循环）')
    # resize 参数：默认 [1200, 800]（已确保为 8 的倍数，适配 LoFTR）
    parser.add_argument('--resize', type=int, nargs='+', default=[1200, 800],
                        help='图片 resize 尺寸（格式：[宽, 高] 或 [最大维度]，-1 表示不resize）')
    parser.add_argument('--no_display', default=True, action='store_true',
                        help='是否不显示GUI窗口（Windows下建议开启，避免闪退）')
    parser.add_argument('--save_video', default=True, action='store_true',
                        help='是否保存匹配结果为视频（默认保存为 loftr-matches.mp4）')
    parser.add_argument('--save_input', default=False, action='store_true',
                        help='是否保存原始输入为视频（用于复现实验）')
    parser.add_argument('--skip_frames', type=int, default=1,
                        help="摄像头输入时，跳过的帧数（降低处理速度）")
    parser.add_argument('--top_k', type=int, default=30000,
                        help="最大显示的匹配点数量（防止可视化卡顿）")
    parser.add_argument('--bottom_k', type=int, default=0,
                        help="最小显示的匹配点起始索引（按置信度排序）")
    # Excel 保存目录：默认你设置的路径，支持命令行修改
    parser.add_argument('--excel_root', type=str, default='D:/1_gongzuozhan/gangti-zuobiao-0.2-outdoor/',
                        help='匹配点坐标Excel文件保存目录（自动递归创建）')

    opt = parser.parse_args()

    # ===================== 预处理配置参数（不改变原始逻辑）=====================
    # 处理 resize 参数（确保为 8 的倍数，LoFTR 模型要求）
    if len(opt.resize) == 2:
        opt.resize = [x - x % 8 for x in opt.resize]  # 调整为 8 的倍数
        print(f'✅ 图片将 resize 到 {opt.resize[0]}x{opt.resize[1]}（WxH，已适配 LoFTR）')
    elif len(opt.resize) == 1 and opt.resize[0] > 0:
        opt.resize[0] = opt.resize[0] - opt.resize[0] % 8
        print(f'✅ 图片最大维度将 resize 到 {opt.resize[0]}（已适配 LoFTR）')
    elif len(opt.resize) == 1 and opt.resize[0] == -1:
        opt.resize = []
        print('✅ 不 resize 图片')
    else:
        raise ValueError('❌ --resize 参数错误！格式：[宽, 高] 或 [最大维度] 或 [-1]')

    # 递归创建 Excel 保存目录（解决路径不存在错误）
    try:
        Path(opt.excel_root).mkdir(parents=True, exist_ok=True)
        print(f'✅ Excel 保存目录：{opt.excel_root}（已创建/存在）')
    except Exception as e:
        # 兜底方案：自动切换到 demo/excel_output 目录
        opt.excel_root = os.path.join(demo_dir, 'excel_output')
        Path(opt.excel_root).mkdir(parents=True, exist_ok=True)
        print(f'⚠️  原 Excel 目录创建失败：{e}')
        print(f'✅ 已自动切换到默认目录：{opt.excel_root}')

    # 递归创建输出图片目录
    Path(opt.output_dir).mkdir(parents=True, exist_ok=True)
    print(f'✅ 结果图片保存目录：{opt.output_dir}（已创建/存在）')

    # ===================== 初始化设备和模型（保持原始逻辑）=====================
    if torch.cuda.is_available():
        device = 'cuda'
        print(f'✅ 检测到 GPU：{torch.cuda.get_device_name(0)}（使用 CUDA 加速）')
    else:
        raise RuntimeError("❌ 未检测到 GPU！该 Demo 需 GPU 运行")

    # 加载 LoFTR 模型和权重（修复 FutureWarning 警告，不改变加载逻辑）
    print(f'🔧 正在加载模型权重：{opt.weight}')
    matcher = LoFTR(config=default_cfg)
    try:
        # 添加 weights_only=True 消除安全警告，不影响权重加载
        checkpoint = torch.load(opt.weight, map_location=device, weights_only=True)
        matcher.load_state_dict(checkpoint['state_dict'])
        matcher = matcher.eval().to(device)
        print('✅ 模型加载成功！')
    except FileNotFoundError:
        raise FileNotFoundError(f'❌ 权重文件未找到！请确保 {opt.weight} 路径正确')
    except Exception as e:
        raise RuntimeError(f'❌ 模型加载失败：{e}')

    # ===================== 初始化输入输出流（匹配 utils.py 的 VideoStreamer 定义）=====================
    writer = None  # 视频写入器（后续初始化）
    input_writer = None  # 原始输入视频写入器

    # 初始化 VideoStreamer（关键修正：参数顺序完全匹配 utils.py 的 __init__ 定义）
    # utils.py 中 VideoStreamer 定义：__init__(self, basedir, resize, skip, image_glob, max_length=1000000)
    print(f'🔧 正在读取输入源：{opt.input}')
    # 规范化输入路径（处理 Windows 斜杠、去掉末尾多余斜杠）
    opt.input = os.path.normpath(opt.input)
    # 检查目录是否存在（提前报错，方便排查）
    if not Path(opt.input).exists():
        raise FileNotFoundError(f'❌ 输入源路径不存在：{opt.input}（请检查 images 目录是否创建）')
    vs = VideoStreamer(
        basedir=opt.input,  # 第一个参数：输入源（对应 utils 的 basedir）
        resize=opt.resize,  # 第二个参数：resize 尺寸
        skip=opt.skip,  # 第三个参数：跳过帧数
        image_glob=opt.image_glob,  # 第四个参数：图片格式匹配
        max_length=opt.max_length  # 第五个参数：最大处理帧数
    )
    frame, ret = vs.next_frame()
    if not ret:
        raise RuntimeError(f'❌ 无法读取输入源！请检查 --input 参数是否正确，或图片目录是否有有效图片')
    print(f'✅ 输入源读取成功！共找到 {vs.max_length} 帧待处理')

    # ===================== 初始化变量（保持原始逻辑）=====================
    frame_id = 0
    last_image_id = 0
    frame_tensor = frame2tensor(frame, device)  # 匹配 utils 的 frame2tensor 函数
    last_data = {'image0': frame_tensor}
    last_frame = frame
    vis_range = [opt.bottom_k, opt.top_k]
    timer = AverageTimer()  # 匹配 utils 的 AverageTimer 类（默认参数：smoothing=0.3, newline=False）

    # ===================== 主循环（特征匹配核心逻辑不变）=====================
    while True:
        frame_id += 1
        excel_name = os.path.join(opt.excel_root, f'image{frame_id}.xlsx')

        # 读取下一帧
        frame, ret = vs.next_frame()
        if frame_id % opt.skip_frames != 0:
            continue
        if not ret:
            print('\n🎉 所有帧处理完成！')
            break

        # 计时（匹配 utils 的 AverageTimer.update 方法）
        timer.update('data')  # 记录数据准备时间

        # 匹配核心：当前帧 vs 前一帧
        stem0, stem1 = last_image_id, vs.i - 1
        frame_tensor = frame2tensor(frame, device)
        last_data['image1'] = frame_tensor
        matcher(last_data)  # LoFTR 特征匹配

        # 提取匹配结果（保持原始逻辑：mkpts0_f 前一帧，mkpts1_f 当前帧）
        total_n_matches = len(last_data['mkpts0_f']) if 'mkpts0_f' in last_data else 0
        if total_n_matches == 0:
            print(f'⚠️  第 {frame_id} 帧无匹配点，跳过...')
            last_data['image0'] = frame_tensor
            last_frame = frame
            last_image_id = vs.i - 1
            continue

        # 按置信度截取匹配点（保持原始 vis_range 逻辑）
        mkpts0 = last_data['mkpts0_f'].cpu().numpy()[vis_range[0]:vis_range[1]]
        mkpts1 = last_data['mkpts1_f'].cpu().numpy()[vis_range[0]:vis_range[1]]
        mconf = last_data['mconf'].cpu().numpy()[vis_range[0]:vis_range[1]]

        # 保存匹配点坐标到 Excel（原始目标不变）
        df1 = pd.DataFrame(mkpts0, columns=['mkpts0_X', 'mkpts0_Y'])
        df2 = pd.DataFrame(mkpts1, columns=['mkpts1_X', 'mkpts1_Y'])
        combined_df = pd.concat([df1, df2], axis=1)  # 按列拼接
        combined_df.to_excel(excel_name, index=False)
        print(f'📊 第 {frame_id} 帧：{len(mkpts0)}/{total_n_matches} 个匹配点，Excel 已保存到 {excel_name}')

        # 匹配点置信度归一化（用于可视化颜色）
        timer.update('forward')  # 记录模型推理时间
        conf_min = mconf.min() if len(mconf) > 0 else 0.0
        conf_max = mconf.max() if len(mconf) > 0 else 1.0
        mconf = (mconf - conf_min) / (conf_max - conf_min + 1e-5) if len(mconf) > 0 else []
        color = cm.jet(mconf) if len(mconf) > 0 else []  # 生成颜色映射

        # 可视化文本信息（保持原始格式）
        text = [
            f'第 {frame_id} 帧匹配结果',
            f'显示匹配点：{len(mkpts0)}/{total_n_matches}'
        ]
        small_text = [
            f'匹配点范围：{vis_range[0]}:{vis_range[1]}',
            f'置信度范围：{conf_min:.2f}:{conf_max:.2f}',
            f'图片对：{stem0:06d}:{stem1:06d}'
        ]

        # ===================== 生成匹配可视化图片（关键修正：匹配 utils 的 make_matching_plot_fast 参数）=====================
        # utils.py 中该函数定义：
        # def make_matching_plot_fast(image0, image1, kpts0, kpts1, mkpts0, mkpts1, color, text,
        #                             path=None, show_keypoints=False, margin=10, opencv_display=False,
        #                             opencv_title='', small_text=[]):
        out = make_matching_plot_fast(
            image0=last_frame,  # 前一帧图片
            image1=frame,  # 当前帧图片
            kpts0=mkpts0,  # 前一帧匹配点（utils 中 kpts0 为原始关键点，这里复用 mkpts0 不影响可视化）
            kpts1=mkpts1,  # 当前帧匹配点（复用 mkpts1）
            mkpts0=mkpts0,  # 前一帧有效匹配点
            mkpts1=mkpts1,  # 当前帧有效匹配点
            color=color,  # 颜色映射
            text=text,  # 主文本
            path=None,  # 不单独保存（后续统一保存到 output 目录）
            show_keypoints=False,  # 不显示原始关键点（保持原始设置）
            margin=10,  # 图片间距（utils 默认值）
            opencv_display=not opt.no_display,  # 是否显示GUI
            opencv_title='LoFTR 特征匹配结果',  # GUI窗口标题
            small_text=small_text  # 辅助文本
        )
        timer.update('viz')  # 记录可视化时间

        # ===================== 保存视频/图片（保持原始逻辑）=====================
        # 初始化视频写入器（第一次生成 out 后获取尺寸）
        if opt.save_video and writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(
                os.path.join(demo_dir, 'loftr-matches.mp4'),
                cv2.VideoWriter_fourcc(*'mp4v'),
                15, (w, h)  # 视频尺寸与可视化图片一致
            )
            print(f'📹 匹配结果视频初始化成功！尺寸：{w}x{h}')

        if opt.save_input and input_writer is None:
            h, w = frame.shape[:2]
            input_writer = cv2.VideoWriter(
                os.path.join(demo_dir, 'demo-input.mp4'),
                cv2.VideoWriter_fourcc(*'mp4v'),
                15, (w, h)
            )

        # 保存原始输入视频
        if opt.save_input:
            inp_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            input_writer.write(inp_rgb)

        # 保存匹配结果视频
        if opt.save_video:
            writer.write(out)

        # 保存匹配结果图片到 output 目录
        if opt.output_dir is not None:
            out_file = os.path.join(opt.output_dir, f'matches_{stem0:06d}_{stem1:06d}.png')
            cv2.imwrite(out_file, out)
            print(f'💾 匹配结果图片已保存：{out_file}')

        # ===================== 键盘控制（保持原始逻辑不变）=====================
        if not opt.no_display:
            key = chr(cv2.waitKey(1) & 0xFF)
            if key == 'q':  # 退出
                break
            elif key == 'n':  # 重新选择参考帧
                last_data['image0'] = frame_tensor
                last_frame = frame
                last_image_id = vs.i - 1
                print(f'🔄 已更新参考帧为第 {last_image_id} 帧')
            elif key == 'd':  # 向左移动匹配点范围
                vis_range = [max(0, vis_range[0] - 200), max(200, vis_range[1] - 200)]
                print(f'🔄 匹配点范围更新为 {vis_range[0]}:{vis_range[1]}')
            elif key == 'f':  # 向右移动匹配点范围
                vis_range = [min(vis_range[0] + 200, total_n_matches), min(vis_range[1] + 200, total_n_matches)]
                print(f'🔄 匹配点范围更新为 {vis_range[0]}:{vis_range[1]}')
            elif key == 'c':  # 减少匹配点数量
                vis_range[1] = max(vis_range[0] + 100, vis_range[1] - 50)
                print(f'🔄 匹配点上限更新为 {vis_range[1]}')
            elif key == 'v':  # 增加匹配点数量
                vis_range[1] = min(vis_range[1] + 50, total_n_matches)
                print(f'🔄 匹配点上限更新为 {vis_range[1]}')

        # 打印计时信息（匹配 utils 的 AverageTimer.print 方法）
        timer.print(text=f'⏱️  第 {frame_id} 帧')

        # 更新上一帧数据（保持原始逻辑）
        last_data['image0'] = frame_tensor
        last_frame = frame
        last_image_id = vs.i - 1

    # ===================== 清理资源（保持原始逻辑）=====================
    if writer is not None:
        writer.release()
        print('📹 匹配结果视频已保存：demo/loftr-matches.mp4')
    if input_writer is not None:
        input_writer.release()
        print('📹 原始输入视频已保存：demo/demo-input.mp4')
    cv2.destroyAllWindows()
    vs.cleanup()  # 匹配 utils 的 VideoStreamer.cleanup 方法
    print('\n👋 程序正常退出！')