# 电网设备异物检测系统

面向巡检画面的历史桌面项目，使用 YOLOv7 检测目标，PyQt5 界面显示渲染帧、置信度与各类检出计数。原始运行录像保存在仓库根目录。

## 作品集演示

需要 Python 3.9+ 和包含 `libx264` 的 FFmpeg，Windows 已用 FFmpeg 4.2.2 完成实录转码。若 FFmpeg 未加入 PATH，可使用 `--ffmpeg` 指定其可执行文件。从仓库根目录运行：

```bash
python showcase/build.py
python -m http.server 4173 --directory showcase/dist
```

访问 `http://localhost:4173`，播放原项目录像并查看检测链路。构建会把仓库中的 WMV 转为浏览器兼容的 H.264 MP4。托管时上传 `showcase/dist` 中的页面和录像。生产静态服务器应处理 MP4 的 HTTP Range 请求，以支持拖动进度条。本地的 `http.server` 命令用于检查页面和基础播放。

## 工程实现

- `main.py` 中的 `DetThread` 在独立 Qt 线程完成取帧、推理和后处理，通过信号发送原始帧、结果帧和分类计数。
- `detect.py` 保留 YOLOv7 命令行检测入口，`train.py` 和 `export.py` 保留训练、导出入口。
- `电网设备异物检测系统.wmv` 记录历史应用操作，可作为桌面端运行结果查看。

## 恢复桌面应用

当前快照缺少 `main_win/win.py`、`dialog/rtsp_win.py`、`models/`、`utils/` 和 `pt/` 下的完整工程文件。桌面实时推理需要恢复这些模块，并统一 `main.py` 初始化权重和 `detect.py --weights` 的模型配置。库中现有的 `traced_model.pt` 与历史桌面默认模型的对应关系待核实。
