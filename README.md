# 电网设备异物检测系统

面向巡检画面的历史桌面项目，使用 YOLOv7 检测目标，PyQt5 界面显示渲染帧、置信度与各类检出计数。原始运行录像保存在仓库根目录。

## 作品集演示

需要 Python 3.9+ 和包含 `libx264` 的 FFmpeg，Windows 已用 FFmpeg 4.2.2 完成实录转码。若 FFmpeg 未加入 PATH，可使用 `--ffmpeg` 指定其可执行文件。从仓库根目录运行：

```bash
python showcase/build.py
python -m http.server 4173 --directory showcase/dist
```

打开 `showcase/dist/index.html` 可直接播放录像并跳转到输入选择、风筝检测和鸟巢检测片段。构建将原 WMV 转成 H.264 MP4，同时生成播放器封面、章节文件和可直接阅读的录像文字版。没有 JavaScript 时，仍可阅读文字版并打开对应的 MP4 时间点。部署时上传 `showcase/dist` 下全部文件，启用 MP4 的 HTTP Range 请求以支持章节跳转和拖动播放。本地 `http.server` 命令可检查页面加载和基础播放。

## 工程实现

- `main.py` 中的 `DetThread` 在独立 Qt 线程完成取帧、推理和后处理，通过信号发送原始帧、结果帧和分类计数。
- `detect.py` 保留 YOLOv7 命令行检测入口，`train.py` 和 `export.py` 保留训练、导出入口。
- `电网设备异物检测系统.wmv` 记录历史应用操作，可作为桌面端运行结果查看。

## 恢复桌面应用

当前快照缺少 `main_win/win.py`、`dialog/rtsp_win.py`、`models/`、`utils/` 和 `pt/` 下的完整工程文件。桌面实时推理需要恢复这些模块，并统一 `main.py` 初始化权重和 `detect.py --weights` 的模型配置。仓库中的 `traced_model.pt` 是 TorchScript 跟踪模型。归档里的主模型前向仅返回三路特征张量，`IDetect` 模块未导出前向方法。复现录像中的实时推理需要找回带检测头和类别映射的原始权重，例如录像模型选择器中的 `best_foreign.pt`。
